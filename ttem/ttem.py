#!/usr/bin/env python3
"""ttem: measure the compute parameters of one operation on one board, in one run folder.

Runs on a workstation that reaches the accelerator host over ssh, or on the host itself (--host local).
Site settings (ssh hosts, optional jump host, paths on the host) are read from ttem.conf.json next to this file;
copy ttem.conf.example.json and edit it.

    python3 ttem.py measure --board n300 --host my-n300 --op add --cores 16,56      plan + start on the server + watcher
    python3 ttem.py status  <run>                                                 progress
    python3 ttem.py watch   <run>                                                 follow: download new points, rebuild params.pdf (measure starts it)
    python3 ttem.py stop    <run>                                                 stop the run on the server and the watcher
    python3 ttem.py attach  <run> --host my-n300 [--board n300]                     bring back the local folder of a run from the host
    python3 ttem.py fetch   <run> [--no-extract]                                  download into runs/<board>/<run>/, then extract
    python3 ttem.py extract <run>                                                 parameters + comparison with the paper
    python3 ttem.py extract --board n300 --op add --data ../data/lad/n300 ../data/valops/n300 ../data/opcal/n300
                                                                                  the same extraction on the paper's campaigns
    python3 ttem.py plan    --board n300 --op add --cores 16,56                    only write the plan (look before you run)
    python3 ttem.py start   <run> --host my-n300                                     start a plan written with "plan"
    python3 ttem.py pdf     <run | params.csv>                                    table as PDF again (extract writes it already)

<run> is the run name printed by measure (e.g. 20261207_1530_add_n16-56) or its folder.

Which points one operation needs (kernel faza3/prim, program metal_example_prim, one point = one variant on one core grid):
  energy, kernel ladder (lad_compute.cpp, one tile step per variant, one instruction more than the previous one):
    base   opf base, K=32       acquire/release only: constant power of the same repetition and core count (floor)
    s0     lad s0               step without data          -> eps_step
    c      lad c                + unpack                   -> eps_unpack = c - s0
    cp     lad cp               + pack                     -> eps_pack   = cp - c
    op     lad <op>             + the operation            -> SFPU: op - cp ; FPU: (op - s0) - eps_pack ; matmul: (K32 - K8) / MACs
  time, R issues per acquire (opf_compute.cpp):  t_op = [T(op) - T(ref)] / (128 tiles x K), ref = base (FPU) or copy (SFPU)
  stage times (opcal_compute.cpp):               t_unpack = [T(unpack K=32) - T(base)] / 32,  t_pack = T(pack) - T(base)
Energy per point: E - [P_base + beta (T_chip - T_chip,base)] T, beta from the paper's floor fit (reference/r30_<board>/pod_final_beta_<board>.json).
Every repetition is evaluated on its own; the table gives the median over repetitions and their standard deviation.
"""
import argparse, csv, datetime, json, os, re, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore", message="Mean of empty slice")

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "reference"   # the paper's r30 tables (comparison column) and its floor fit beta
RUNS = HERE / "runs"
CONF = json.loads((HERE / "ttem.conf.json").read_text()) if (HERE / "ttem.conf.json").exists() else {}
SRV = CONF.get("remote_dir", str(HERE / "server_runs"))     # working folder of ttem on the accelerator host
JUMP = CONF.get("jump")                                      # optional ssh jump host, "user@host"
HOSTS = CONF.get("hosts", {})                                # name -> {"address", "port", "user"}
SERVER_ENV = CONF.get("server_env", {})                      # TT_METAL_HOME, TT_EMBER_DIR, TT_EMBER_VENV on the host
MAC = sys.platform == "darwin"
def _grids():
    g = {}
    for n in range(1, 65):
        c = [(w, n // w) for w in range(1, 9) if n % w == 0 and w >= n // w and n // w <= (8 if n == 64 else 7)]
        if c: g[n] = "%dx%d" % min(c, key=lambda x: x[0] - x[1])
    return g
GRID = _grids()                  # n -> "WxH": 16 4x4, 18 6x3, 20 5x4, 21 7x3, 24 6x4, 25 5x5, 28 7x4, ... 49 7x7, 56 8x7
NOMINAL_AICLK = {"n300": 1000, "p100a": 1350}
V_DROP = 0.015                   # VCORE more than 15 mV below the idle value, or AICLK below nominal = operating point changed (paper, Sec. IV)
TILES = 128                      # tiles per core per iteration in lad / opf (tensor 64 n x 2048)
SFPU = ["abs", "relu", "gelu", "gelu_acc", "square", "tanh", "recip", "exp", "log", "sqrt", "sigmoid", "silu", "tc_bf16_u16"]
ABS = {"log", "sqrt"}            # need |N(0,1)| inputs; their reference is cp / copy with the same inputs
FPU = ["add", "sub", "mul", "badd_row", "badd_col", "badd_scal", "bmul_row", "bmul_col", "bmul_scal",
       "rsum_row", "rsum_col", "rsum_scal", "rmax_row", "transpose"]
FIDS = ["LoFi", "HiFi2", "HiFi3", "HiFi4"]
# probe iterations from the paper's plans (lad_plan / valops_plan): about 1 s per probe on 16 cores
PROBE_LAD = {"s0": 65104, "c": 55803, "cp": 39062, "abs": 16009, "relu": 13658, "gelu": 11097, "gelu_acc": 1288, "square": 9322,
             "tanh": 5945, "recip": 5572, "exp": 4639, "log": 3727, "sqrt": 3117, "sigmoid": 2330, "silu": 2250, "tc_bf16_u16": 20889}
PROBE_OPF = {"base": 1500, "copy": 4882, "relu": 1953, "square": 1953, "abs": 1953, "sqrt": 837, "recip": 732, "tanh": 837,
             "log": 585, "exp": 366, "gelu": 976, "silu": 585, "sigmoid": 585, "mul": 1627, "tc_bf16_u16": 1953}


# ============================================================================ plan
def prim(point, n, mode, op, k, dist="randn", fid="HiFi4", args=None, probe=2000):
    """One plan row for metal_example_prim. 'check' must appear in summary.txt (the program echoes its compile-time options)."""
    if mode.startswith("opcal"):           # stage-time kernels: the paper's opcal settings (no resident tiles, uniform data)
        env = f"PRIM_MODE={mode} PRIM_OP={op} PRIM_DST=same STREAM_K={k}"
        chk = f"mode={mode} K={k} op={op} dst=same "
        args = args or "1024 2048"
    else:                                  # lad / opf: 16 resident random tiles per operand, bf16
        env = (f"PRIM_MODE={mode} PRIM_OP={op} PRIM_DST=same STREAM_K={k} PRIM_DIST={dist} PRIM_FID={fid} PRIM_NR=16 "
               f"PRIM_FMT=bf16 PRIM_INITEACH=0")
        chk = f"mode={mode} K={k} op={op} dst=same nr=16 dist={dist} fid={fid} fmt=bf16"
        args = args or f"{64 * n} 2048"
    return dict(point=f"{point}_n{n}", app="prim", grid=GRID[n], cores=n, args=args, env=env, check=chk, probe_iters=probe)

def parse_ops(x):
    groups = {"all": SFPU + FPU + ["matmul"], "sfpu": SFPU, "fpu": FPU}
    ops = []
    for o in x.split(","):
        for p in groups.get(o, [o]):
            if p not in SFPU + FPU + ["matmul"]: sys.exit(f"unknown operation {p}; known: {', '.join(SFPU + FPU + ['matmul'])}, or all / sfpu / fpu")
            if p not in ops: ops.append(p)
    return ops

def parse_cores(x):
    """16,56  |  16-56 (every core count with a rectangular grid in the range)  |  all  |  mixed: 1,4,16-56"""
    out = []
    for p in x.split(","):
        if p == "all": out += [n for n in GRID if 16 <= n <= 56]
        elif "-" in p:
            lo, hi = map(int, p.split("-")); out += [n for n in GRID if lo <= n <= hi]
        elif int(p) in GRID: out.append(int(p))
        else: sys.exit(f"no rectangular grid for {p} cores; possible: {', '.join(map(str, sorted(GRID)))}")
    return sorted(set(out))

def make_plan(ops, cores, stages=True):
    rows = {}
    def add(r): rows.setdefault(r["point"], r)
    for n in cores:
        add(prim("base_k32", n, "opf", "base", 32, probe=PROBE_OPF["base"]))
        add(prim("lad_s0", n, "lad", "s0", 1, probe=PROBE_LAD["s0"]))
        add(prim("lad_c", n, "lad", "c", 1, probe=PROBE_LAD["c"]))
        add(prim("lad_cp", n, "lad", "cp", 1, probe=PROBE_LAD["cp"]))
        if any(o in ABS for o in ops): add(prim("lad_cp_abs", n, "lad", "cp", 1, "absrandn", probe=PROBE_LAD["cp"]))
        for op in ops:
            if op == "matmul":
                for f in FIDS:
                    add(prim(f"lad_mm{f}_k8", n, "lad", "matmul", 8, fid=f, probe=5278))
                    add(prim(f"lad_mm{f}_k32", n, "lad", "matmul", 32, fid=f, probe=1468))
                    add(prim(f"opf_mm{f}_k32", n, "opf", "matmul", 32, fid=f, probe=1200))
                continue
            dist = "absrandn" if op in ABS else "randn"
            add(prim(f"lad_{op}", n, "lad", op, 1, dist, probe=PROBE_LAD.get(op, 26041)))
            if op in SFPU:
                add(prim("opf_copy" + ("abs" if op in ABS else "") + "_k16", n, "opf", "copy", 16, dist, probe=PROBE_OPF["copy"]))
                add(prim(f"opf_{op}_k16", n, "opf", op, 16, dist, probe=PROBE_OPF.get(op, 1000)))
            else:
                add(prim(f"opf_{op}_k32", n, "opf", op, 32, probe=PROBE_OPF.get(op, 1953)))
        if stages:
            add(prim("opcal_base_k1", n, "opcal", "base", 1, probe=200000))
            add(prim("opcal_unpack_k32", n, "opcal", "unpack", 32, probe=10000))
            add(prim("opcal_pack_k1", n, "opcal_pack", "base", 1, probe=100000))
    return list(rows.values())

def label(ops, cores):
    o = ("all" if set(ops) == set(SFPU + FPU + ["matmul"]) else "sfpu" if set(ops) == set(SFPU) else "fpu" if set(ops) == set(FPU)
         else "-".join(ops) if len(ops) <= 3 else f"{len(ops)}ops")
    c = f"{cores[0]}to{cores[-1]}" if len(cores) > 3 else "-".join(map(str, cores))
    return f"{o}_n{c}"

def write_plan(a):
    ops, cores = parse_ops(a.op), parse_cores(a.cores)
    rows = make_plan(ops, cores, not a.no_stages)
    name = f"{datetime.datetime.now():%Y%m%d_%H%M}_{label(ops, cores)}"
    d = RUNS / a.board / name; d.mkdir(parents=True)
    with open(d / "plan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    (d / "run.conf").write_text(f"REPS={a.reps}\nTARGET_S={a.target:g}\nTRIM_MS={a.trim_ms:g}\n")
    man = dict(run=name, board=a.board, op=",".join(ops), ops=ops, cores=cores, reps=a.reps, stages=not a.no_stages, points=len(rows),
               created=datetime.datetime.now().isoformat(timespec="seconds"), host=getattr(a, "host", None),
               server_dir=f"{SRV}/runs/{a.board}/{name}")
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    variants = len({r["env"] for r in rows})
    est = (variants * 8 + len(rows) * 12 + len(rows) * (a.target + 10) * a.reps + 150 * a.reps) / 60
    for r in rows[:40]: print(f"  {r['point']:24s} grid {r['grid']:4s}  {r['env']}")
    if len(rows) > 40: print(f"  ... ({len(rows) - 40} more, see plan.csv)")
    print(f"plan: {d}\n  {len(ops)} operations, {len(cores)} core counts ({', '.join(map(str, cores))}), {len(rows)} points x {a.reps} repetitions"
          f"\n  about {est / 60:.1f} h ({est:.0f} min) without failed points")
    return d, man


# ============================================================================ server
def ssh(host, cmd, stdin=None, capture=True, stdout=None):
    """Run a shell command on the accelerator host: "local" = this machine, otherwise a host from ttem.conf.json."""
    if host == "local":
        c = ["bash", "-c", cmd]
    else:
        h = HOSTS.get(host) or sys.exit(f"unknown host {host}; add it to ttem.conf.json (known: {', '.join(HOSTS) or 'none'}, or local)")
        o = ["-o", "LogLevel=ERROR", "-o", "ConnectTimeout=30"]
        if JUMP: o += ["-J", JUMP]
        if h.get("port"): o += ["-p", str(h["port"])]
        c = ["ssh", *o, (f"{h['user']}@" if h.get("user") else "") + h.get("address", host), cmd]
    if stdout is not None: return subprocess.run(c, stdout=stdout, stderr=subprocess.PIPE)
    return subprocess.run(c, input=stdin, capture_output=capture)

def find_run(x):
    p = Path(x)
    if p.is_dir() and (p / "manifest.json").exists(): return p
    hits = list(RUNS.glob(f"*/{x}"))
    return hits[0] if hits else sys.exit(f"run {x} not found under {RUNS}")

def site_conf(host):
    """Settings for ttem_run.sh on the card host: server_env of ttem.conf.json; on the card host itself ("local") the paths
    may also come from the environment, and TT-Ember defaults to the copy in this repository."""
    env = dict(SERVER_ENV)
    if host == "local":
        for k in ("TT_METAL_HOME", "TT_EMBER_DIR", "TT_EMBER_VENV"):
            if k in os.environ: env.setdefault(k, os.environ[k])
        env.setdefault("TT_EMBER_DIR", str(HERE.parent / "third_party" / "ember-tools-sweep"))
        sub = HERE.parent / "third_party" / "tt-metal"                    # the submodule, once built
        if (sub / "build_Release").is_dir(): env.setdefault("TT_METAL_HOME", str(sub))
    return "".join(f"export {k}='{v}'\n" for k, v in env.items()).encode()

def start(d, man, host, watch=True):
    man["host"] = host; man["server_dir"] = f"{SRV}/runs/{man['board']}/{man['run']}"   # from the settings in force at start
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    srv = man["server_dir"]
    # upload to a temporary name and mv: a driver that is already running keeps reading its old file
    r = ssh(host, f"mkdir -p {SRV}/bin && cat > {SRV}/bin/.ttem_run.sh.$$ && mv {SRV}/bin/.ttem_run.sh.$$ {SRV}/bin/ttem_run.sh", stdin=(HERE / "server/ttem_run.sh").read_bytes())
    if r.returncode: sys.exit(f"upload of the driver failed: {r.stderr.decode()}")
    r = ssh(host, f"cat > {SRV}/bin/site.conf", stdin=site_conf(host))
    if r.returncode: sys.exit(f"upload of site.conf failed: {r.stderr.decode()}")
    tar = subprocess.run(["tar", "cf", "-", "-C", str(d), "plan.csv", "run.conf", "manifest.json"], capture_output=True,
                         env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
    r = ssh(host, f"mkdir -p {srv} && tar xf - -C {srv}", stdin=tar)
    if r.returncode: sys.exit(f"upload of the plan failed: {r.stderr.decode()}")
    r = ssh(host, f"cd {srv} && (setsid nohup bash {SRV}/bin/ttem_run.sh {srv} > {srv}/nohup.txt 2>&1 < /dev/null &); sleep 4; tail -3 {srv}/log.txt")
    print(r.stdout.decode().strip() or r.stderr.decode().strip())
    print(f"\nstarted on {host}: {srv}\n  progress: python3 ttem.py status {man['run']}")
    if watch: spawn_watch(d, man)

def status(a):
    d = find_run(a.run); man = json.loads((d / "manifest.json").read_text()); s = man["server_dir"]
    r = ssh(man["host"], f"cd {s} && tail -4 log.txt; echo; echo ok=$(grep -c ',ok,' status.csv 2>/dev/null) "
                         f"fail=$(grep -c ',fail,' status.csv 2>/dev/null) mismatch=$(grep -c ',mismatch,' status.csv 2>/dev/null) "
                         f"of {man['points'] * man['reps']}; [ -f DONE ] && echo DONE || echo running")
    print(r.stdout.decode().strip() or r.stderr.decode().strip())

def pull(d, man):
    """Download what is new on the server: the small top-level files always, a point folder only once it is measured.
    Returns (number of measured points here, whether the server wrote DONE), or None if the server could not be reached."""
    srv = man["server_dir"]
    r = ssh(man["host"], f"cd {srv} && find rep_* -name program_intervals.csv 2>/dev/null; ls")
    if r.returncode: print(r.stderr.decode().strip()); return None
    lines = r.stdout.decode().split()
    remote = {str(Path(x).parents[1]) for x in lines if x.endswith("program_intervals.csv")}
    new = sorted(x for x in remote if not (d / x / "regular" / "program_intervals.csv").exists())
    top = [x for x in ("log.txt", "iters.csv", "status.csv", "DONE") if x in lines]
    p = subprocess.Popen(["tar", "xf", "-", "-C", str(d)], stdin=subprocess.PIPE)
    r = ssh(man["host"], f"cd {srv} && tar cf - --exclude='*.bin' --exclude=Figures {' '.join(top + new)}", stdout=p.stdin)
    p.stdin.close(); p.wait()
    if r.returncode: print(r.stderr.decode().strip()); return None
    return len(remote), "DONE" in lines, len(new)

def fetch(a):
    d = find_run(a.run); man = json.loads((d / "manifest.json").read_text())
    got = pull(d, man)
    if got is None: sys.exit("host not reachable (check ssh access to the card host)")
    k, done, new = got; print(f"{d}: {k} measured points ({new} new){'' if done else ', run still going'}")
    if k and not a.no_extract and man.get("kind") != "campaign":     # straight on to the parameters, params.csv and params.pdf
        extract(argparse.Namespace(run=a.run))

def watch(a):
    """Follow a run until the server writes DONE: every --every seconds download the new points and,
    if there are any, recompute params.csv / params.pdf. At the end a Mac notification and the PDF opens."""
    import time
    d = find_run(a.run); man = json.loads((d / "manifest.json").read_text()); seen = -1
    total = man["points"] * man["reps"]
    while True:
        got = pull(d, man); now = datetime.datetime.now().strftime("%H:%M:%S")
        if got is None: print(f"{now} server not reachable, trying again", flush=True)
        else:
            k, done, new = got
            print(f"{now} {k}/{total} points measured, {new} new", flush=True)
            if k != seen and k and man.get("kind") != "campaign":
                try: extract(argparse.Namespace(run=a.run))
                except SystemExit as e: print(f"extract: {e}")
                except Exception as e: print(f"extract failed: {e!r}")
                seen = k
            if done:
                msg = f"{man['run']}: done, {k}/{total} points"
                print(f"{now} {msg}", flush=True)
                if MAC:
                    subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "ttem"'])
                    if (d / "results" / "params.pdf").exists(): subprocess.run(["open", str(d / "results" / "params.pdf")])
                return
        sys.stdout.flush(); time.sleep(a.every)

def spawn_watch(d, man, every=60):
    """Start the watcher detached in the background (survives closing the terminal); on macOS caffeinate keeps it awake."""
    log = open(d / "watch.log", "a")
    p = subprocess.Popen((["caffeinate", "-i"] if MAC else []) + [sys.executable, "-u", str(HERE / "ttem.py"), "watch", man["run"], "--every", str(every)],
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd=HERE)
    print(f"watcher started (pid {p.pid}): new points are downloaded every {every} s and results/params.pdf is rebuilt\n"
          f"  follow it:  tail -f {d.relative_to(HERE)}/watch.log")

def attach(a):
    """Recreate the local folder of a run that exists on the server (e.g. after it was deleted locally), then follow it."""
    srv = f"{SRV}/runs/{a.board}/{a.run}"; d = RUNS / a.board / a.run; d.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen(["tar", "xf", "-", "-C", str(d)], stdin=subprocess.PIPE)
    r = ssh(a.host, f"cd {srv} && tar cf - manifest.json plan.csv run.conf", stdout=p.stdin); p.stdin.close(); p.wait()
    if r.returncode or not (d / "manifest.json").exists(): sys.exit(f"run {a.run} not found on {a.host}: {r.stderr.decode().strip()}")
    man = json.loads((d / "manifest.json").read_text()); man["host"] = a.host; (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"{d}: restored from {a.host}")
    if not a.no_watch: spawn_watch(d, man)

def stop(a):
    """Stop a run on the server (driver, TT-Ember, program, telemetry), reset the card and stop the local watcher."""
    d = find_run(a.run); man = json.loads((d / "manifest.json").read_text()); srv = man["server_dir"]
    subprocess.run(["pkill", "-f", f"ttem.py watch {re.escape(man['run'])}"])
    # patterns start with [x] so that pkill does not match the remote shell that runs this very command
    r = ssh(man["host"], f"pkill -f '[t]tem_run.sh {re.escape(srv)}'; sleep 1; pkill -f '[e]mber-tools-sweep/auto.py'; "
                         f"pkill -9 -f '[m]etal_example_'; pkill -f '[t]ools/umd/telemetry'; sleep 2; "
                         f"echo \"$(date '+%F %T') stopped by ttem stop\" >> {srv}/log.txt; tt-smi -r > /dev/null 2>&1; "
                         f"ps -eo pid,args | grep -v \"^ *$$ \" | grep -E '[t]tem_run|[m]etal_example_|[a]uto.py|[u]md/telemetry' || echo 'nothing running on the card'")
    print(r.stdout.decode().strip() or r.stderr.decode().strip())


# ============================================================================ extract
def read_points(root):
    """Every measured point under root (new ttem runs and the paper's campaigns), with its kernel variant from run.txt
    and the chip's operating point over the measured interval from the telemetry (temperature, AICLK, VCORE)."""
    rows = []
    for f in sorted(Path(root).glob("rep_*/*/*/regular/program_intervals.csv")):
        kv = dict(x.split("=", 1) for x in open(f.parents[1] / "run.txt").read().split() if "=" in x)
        g = lambda new, old, dflt=None: kv.get(new, kv.get(old, dflt))
        r = list(csv.DictReader(open(f)))[0]; t0, t1 = r["interval_start"], r["interval_end"]
        trim = run_trim_s(root)                  # the window the parser averaged over: [t0 + trim, t1 - trim]
        if trim > 0.002:
            T0, T1 = datetime.datetime.fromisoformat(t0), datetime.datetime.fromisoformat(t1)
            t0 = str(T0 + datetime.timedelta(seconds=trim)); t1 = str(T1 - datetime.timedelta(seconds=trim))
        tc, clk = [], []
        tf = f.parent / "telemetry.txt"          # missing in some early campaigns
        if tf.exists():
            for l in open(tf, errors="ignore"):
                p = l.split(" - ")
                if len(p) >= 3 and "Chip ID 0" in p[1] and t0 <= p[0] <= t1:
                    tc.append(float(re.search(r"Chip ([0-9.]+)", p[2]).group(1)))
                    c = re.search(r"AICLK ([0-9]+)", p[2]); c and clk.append(float(c.group(1)))
        it = int(kv["iters"])
        rows.append(dict(src=str(root), rep=f.parents[3].name, point=f.parents[2].name, n=int(r["cores"]),
                         mode=g("PRIM_MODE", "mode"), op=g("PRIM_OP", "op"), k=int(g("STREAM_K", "k")), dist=g("PRIM_DIST", "dist", "unif"),
                         fid=g("PRIM_FID", "fid", "HiFi4"), fmt=g("PRIM_FMT", "fmt", "bf16"), ie=g("PRIM_INITEACH", "ie", "0"),
                         iters=it, T_it=float(r["algo_time_s_reported"]) / it,
                         E_it=float(r["avg_power_vi_w"]) * float(r["algo_time_s_reported"]) / it,
                         window_s=float(r.get("window_s") or "nan"),
                         P=float(r["avg_power_vi_w"]), V=float(r["avg_vcore_v"]), Tc=float(np.mean(tc)) if tc else np.nan,
                         AICLK=float(np.median(clk)) if clk else np.nan))
    return rows

def run_trim_s(root):
    """TRIM_MS of the run (run.conf), in seconds; runs before 7. 12. 2026 and the paper's campaigns used 1 ms."""
    c = Path(root) / "run.conf"
    if c.exists():
        m = re.search(r"TRIM_MS=([0-9.]+)", c.read_text())
        if m: return float(m.group(1)) / 1000.0
    return 0.001

def write_campaign(a):
    """A run from one of the paper's plan files (pod, pod2c, pod2h, dmcal, gapc2c, gapmc, noc2), measured with ttem_run.sh.
    dmcal plans (board,kernel,mode,R,W,nocr,nocw,grid,cores,iters) are converted to the common plan format."""
    src = Path(a.plan_file); rows = list(csv.DictReader(open(src)))
    if "mode" in rows[0] and "R" in rows[0]:            # dmcal
        rows = [dict(point=x["kernel"], app="dmcal", grid=x["grid"], cores=x["cores"], args="1024 2048",
                     env=f"DM_MODE={x['mode']} DM_R={x['R']} DM_W={x['W']} DM_NOC_R={x['nocr']} DM_NOC_W={x['nocw']}",
                     check=f"mode={x['mode']} R={x['R']} W={x['W']} nocr={x['nocr']} nocw={x['nocw']} data=random",
                     probe_iters=str(max(2, int(int(x["iters"]) / 3)))) for x in rows]
    else:
        rows = [{("point" if k == "kernel" else k): v for k, v in x.items()} for x in rows]
    name = f"{datetime.datetime.now():%Y%m%d_%H%M}_{a.name}"
    d = RUNS / a.board / name; d.mkdir(parents=True)
    with open(d / "plan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["point", "app", "grid", "cores", "args", "env", "check", "probe_iters"], lineterminator="\n",
                           extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    conf = f"REPS={a.reps}\nTARGET_S={a.target:g}\nTRIM_MS={a.trim_ms:g}\n"
    if a.cold: conf += "COLD=1\nCOOL_S=600\n"
    if a.warmups: conf += f"WARMUPS={a.warmups}\n"
    (d / "run.conf").write_text(conf)
    man = dict(run=name, board=a.board, kind="campaign", op=a.name, ops=[], cores=sorted({int(x["cores"]) for x in rows}), reps=a.reps,
               points=len(rows), plan_file=str(src), created=datetime.datetime.now().isoformat(timespec="seconds"),
               host=getattr(a, "host", None), server_dir=f"{SRV}/runs/{a.board}/{name}")
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    est = (len(rows) * 12 + len(rows) * (a.target + 10) * a.reps + 150 * a.reps + (600 if a.cold else 0)) / 60
    print(f"campaign: {d}\n  {len(rows)} points x {a.reps} repetitions, about {est / 60:.1f} h; run.conf: {conf.strip().replace(chr(10), ' ')}")
    return d, man

def extract(a):
    if a.run:
        d = find_run(a.run); man = json.loads((d / "manifest.json").read_text())
        board, ops, roots, out = man["board"], man.get("ops") or man["op"].split(","), [d], d / "results"
        title = f"{board}, {roots[0].name}"
    else:
        board, ops, roots = a.board, parse_ops(a.op), [Path(x) for x in a.data]
        out = HERE / "results" / f"{board}_{a.op.replace(',', '-')}_paper_data"; title = f"{board}, {a.op} (paper campaigns)"
    if getattr(a, "out", None): out = Path(a.out)                       # artifact: output folder chosen by the caller
    # artifact: --beta-json selects the floor fit (the final paper uses the r30 fit of pod_final.py, paper/scripts/r30_<board>)
    beta = json.load(open(getattr(a, "beta_json", None) or REF / f"r30_{board}" / f"pod_final_beta_{board}.json"))["beta_W_per_C"]
    m = pd.DataFrame([p for r in roots for p in read_points(r)])
    if m.empty: sys.exit("no measured points found")
    m = m[(m.fmt == "bf16") & (m.ie.astype(str) == "0")].copy()
    # operating point: VCORE more than V_DROP below the idle kernel of the same repetition, or AICLK below nominal
    vref = m[(m["mode"] == "opf") & (m.op == "base")].groupby(["src", "rep"]).V.max()
    m["V_ref"] = [vref.get((s_, r_), np.nan) for s_, r_ in zip(m.src, m.rep)]
    m["dvfs"] = (m.V < m.V_ref - V_DROP) | (m.AICLK < NOMINAL_AICLK.get(board, 0) - 5)
    out.mkdir(parents=True, exist_ok=True); m.to_csv(out / "points.csv", index=False)
    print(f"{board}, {', '.join(ops)}: {len(m)} points, {int(m.dvfs.sum())} with a changed operating point; beta = {beta:.3f} W/C")

    def pick(src, rep, n, **c):
        x = m[(m.src == src) & (m.rep == rep) & (m.n == n)]
        for k, v in c.items(): x = x[x[k] == v]
        return x.iloc[0] if len(x) else None
    def dyn(x, b):          # dynamic energy per iteration: measured energy minus the floor at the run's own chip temperature
        return x.E_it - (b.P + beta * (x.Tc - b.Tc)) * x.T_it
    res = []
    for n in sorted(set(m.n)):
        vals = {}
        for (src, rep), _ in m[m.n == n].groupby(["src", "rep"]):
            P = lambda **c: pick(src, rep, n, **c)
            v = {}
            def put(name, val, *pts):      # value of one parameter in this repetition + the points it was computed from
                pts = [p for p in pts if p is not None]
                v[name] = (val, any(bool(p.dvfs) for p in pts), min((p.V for p in pts), default=np.nan))
            ob, ou, opk = P(mode="opcal", op="base", k=1), P(mode="opcal", op="unpack", k=32), P(mode="opcal_pack", op="base", k=1)
            if ob is not None:                                                          # stage times need no floor
                step = lambda x: x.T_it / (2048 / n) * 1e9                             # ns per tile per core (tensor 1024 x 2048)
                if ou is not None: put("t_unpack [ns/tile]", (step(ou) - step(ob)) / 32, ob, ou)
                if opk is not None: put("t_pack [ns/tile]", step(opk) - step(ob), ob, opk)
            b = P(mode="opf", op="base", k=32)
            if b is not None:
                dd = lambda x: dyn(x, b) / (n * TILES) if x is not None else np.nan     # J per tile step
                s0, c, cpn = P(mode="lad", op="s0"), P(mode="lad", op="c"), P(mode="lad", op="cp", dist="randn")
                put("eps_step [pJ/tile]", dd(s0) * 1e12, s0, b)
                put("eps_unpack [pJ/el]", (dd(c) - dd(s0)) / 1024 * 1e12, c, s0, b)
                put("eps_pack [pJ/el]", (dd(cpn) - dd(c)) / 1024 * 1e12, cpn, c, b)
                for op in ops:
                    if op == "matmul":
                        for f in FIDS:
                            k32, k8 = P(mode="lad", op="matmul", fid=f, k=32), P(mode="lad", op="matmul", fid=f, k=8)
                            if k32 is not None and k8 is not None: put(f"eps_MAC {f} [pJ/MAC]", (dd(k32) - dd(k8)) / (24 * 32768) * 1e12, k32, k8, b)
                            o = P(mode="opf", op="matmul", fid=f, k=32)
                            if o is not None: put(f"t_op matmul {f} [ns/tile]", (o.T_it - b.T_it) / (TILES * 32) * 1e9, o, b)
                        continue
                    dist = "absrandn" if op in ABS else "randn"
                    x, cp = P(mode="lad", op=op, dist=dist), P(mode="lad", op="cp", dist=dist)
                    if x is not None:
                        if op in SFPU: put(f"eps_{op} [pJ/el]", (dd(x) - dd(cp)) / 1024 * 1e12, x, cp, b)
                        else: put(f"eps_{op} [pJ/el]", ((dd(x) - dd(s0)) - (dd(cpn) - dd(c))) / 1024 * 1e12, x, s0, cpn, c, b)
                    kk = 16 if op in SFPU else 32
                    o, ref = P(mode="opf", op=op, k=kk, dist=dist), (P(mode="opf", op="copy", k=16, dist=dist) if op in SFPU else b)
                    if o is not None and ref is not None:
                        put(f"t_{op} [ns/tile]", (o.T_it - ref.T_it) / (TILES * kk) * 1e9, o, ref)
                        put(f"eps_{op}, R-issue check [pJ/el]", (dyn(o, b) - dyn(ref, b)) / (n * TILES * kk * 1024) * 1e12, o, ref, b)
                for nm, x in (("lad_s0", s0), ("lad_c", c), ("lad_cp", cpn)):
                    if x is not None: put(f"t_step {nm} [ns/tile]", x.T_it / TILES * 1e9, x)
            for k, t in v.items(): vals.setdefault(k, []).append(t)
        for k, lst in vals.items():
            arr = np.array([t[0] for t in lst if np.isfinite(t[0])], dtype=float)
            if len(arr): res.append(dict(param=k, n=n, value=np.median(arr), sd=np.std(arr, ddof=1) if len(arr) > 1 else np.nan, reps=len(arr),
                                         dvfs=any(t[1] for t in lst), V_min=np.nanmin([t[2] for t in lst]) if any(np.isfinite(t[2]) for t in lst) else np.nan))
    r = pd.DataFrame(res)
    if r.empty: sys.exit("not enough points for any parameter (is the base point there?)")
    q = lambda name: r[r.param == name].set_index("n")
    t_unp, t_pk, t_cp = q("t_unpack [ns/tile]"), q("t_pack [ns/tile]"), q("t_step lad_cp [ns/tile]")
    for n in sorted(set(t_unp.index) & set(t_pk.index) & set(t_cp.index)):
        r.loc[len(r)] = dict(param="t_sync [ns/tile]", n=n, value=t_cp.value[n] - max(t_unp.value[n], t_pk.value[n]), sd=np.nan, reps=np.nan,
                             dvfs=bool(t_unp.dvfs[n] or t_pk.dvfs[n] or t_cp.dvfs[n]), V_min=min(t_unp.V_min[n], t_pk.V_min[n], t_cp.V_min[n]))
    r["paper"] = [paper_value(board, p, n) for p, n in zip(r.param, r.n)]
    r["diff_%"] = (r.value / r.paper - 1) * 100
    # the value printed in the paper's tables: 56 cores for eps_sync, 16 cores for everything else
    r["paper_table"] = [paper_value(board, p, 56 if p.startswith("eps_step") else 16) for p in r.param]
    r.round(4).to_csv(out / "params.csv", index=False)
    table(r, out, title, m)
    print(f"\n-> {out}/params.pdf, params_table.md/.csv (readable), params.csv (one row per parameter and core count), points.csv")

WARN_PCT, BAD_PCT = 3.0, 10.0     # |difference| from the paper: under 3 % fine, 3-10 % yellow, over 10 % red
RED, YELLOW, GREY, HEAD = "#f4b6b0", "#fbe59a", "#999999", "#eeeeee"

def rank(p):
    """Order of the rows: stages common to every step, operations in the paper's order, then times."""
    name = p.rsplit(" [", 1)[0]; ops = SFPU + FPU
    first = {"eps_step": 0, "eps_unpack": 1, "eps_pack": 2, "t_unpack": 10, "t_pack": 11, "t_sync": 12}
    if name in first: return (first[name], 0)
    if name.startswith("eps_MAC"): return (5, FIDS.index(name.split()[1]))
    if name.startswith("t_op matmul"): return (15, FIDS.index(name.split()[2]))
    if name.startswith("eps_"): return (3, ops.index(name[4:]) if name[4:] in ops else 99)
    if name.startswith("t_"): return (13, ops.index(name[2:]) if name[2:] in ops else 99)
    return (99, 0)

def paper_symbol(p):
    """Parameter name as written in the paper (LaTeX), the paper's unit and the scale factor from ttem's unit."""
    name = p.rsplit(" [", 1)[0]
    m = lambda s: r"$\varepsilon_{\mathrm{" + s.replace("_", r"\_") + "}}$"
    if name == "eps_step": return m("sync"), "nJ", 1e-3
    if name.startswith("eps_MAC"): return m("MAC") + " " + name.split()[1], "pJ", 1.0
    if name.startswith("eps_"): return m(name[4:]), "pJ", 1.0
    if name.startswith("t_op matmul"): return r"$t_{\mathrm{inner}}$ " + name.split()[2], "ns", 1.0
    if name.startswith("t_"): return r"$t_{\mathrm{" + name[2:].replace("_", r"\_") + "}}$", "ns", 1.0
    return name, "", 1.0

def fmt(v):
    if not np.isfinite(v): return "—"
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}" if abs(v) < 100 else f"{v:.0f}"

def table(r, out, title, m=None):
    """Readable tables: params_table.csv / .md (every parameter and core count) and params.pdf:
    page 1 comparison with the paper (16 and 56 cores), then energies and times per core count, then the operating point."""
    r = r[~r.param.str.contains("check") & ~r.param.str.startswith("t_step")].copy()     # auxiliary rows stay in params.csv only
    if "dvfs" not in r: r["dvfs"] = False
    r["dvfs"] = r.dvfs.astype(str).str.lower().isin(["true", "1"])
    r = r.assign(_k=r.param.map(rank)).sort_values(["_k", "n"])
    rows = []
    for _, x in r.iterrows():
        sym, unit, k = paper_symbol(x.param); d = x["diff_%"]
        rows.append({"parameter": sym, "unit": unit, "cores": int(x.n), "measured": fmt(x.value * k), "paper": fmt(x.paper * k),
                     "difference": f"{round(d, 1) + 0.0:+.1f} %" if np.isfinite(d) else "—", "operating point": "DVFS" if x.dvfs else ""})
    w = pd.DataFrame(rows)
    md = [f"# {title}", "", f"Measured: median over repetitions. Paper: the paper's campaign at the same core count "
          f"(the paper's tables give ε_sync at 56 cores, the rest at 16). Difference = (measured − paper) / paper. "
          f"DVFS: the firmware lowered VCORE (> {V_DROP * 1000:.0f} mV) or AICLK in one of the parameter's points.", "",
          "| " + " | ".join(w.columns) + " |", "|" + "---|" * len(w.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in w.values]
    (out / "params_table.md").write_text("\n".join(md) + "\n")
    w.to_csv(out / "params_table.csv", index=False)
    pdf_report(r, w, m, title, out / "params.pdf")
    ns = sorted(r.n.unique())
    if len(ns) > 2:
        mat = r.pivot_table(index="param", columns="n", values="value", aggfunc="first")
        mat = mat.loc[sorted(mat.index, key=rank)]
        print(f"\n{title}\n" + mat.round(1).to_string())
    else:
        print(f"\n{title}\n" + w.to_string(index=False))

def draw(pdf, title, header, cells, style, colw, foot, per_page=36, left=1):
    """One table over as many pages as needed. style[i][j] = (face colour or None, bold, text colour or None)."""
    import matplotlib.pyplot as plt
    for k in range(0, max(len(cells), 1), per_page):
        part, st = cells[k:k + per_page], style[k:k + per_page]
        import textwrap
        W, h = sum(colw), 0.24 * (len(part) + 1); Wf = max(W + 0.5, 8.0)
        lines = [l for para in foot.split("\n") for l in textwrap.wrap(para, int((Wf - 0.5) * 15))]
        fb = 0.25 + 0.14 * len(lines); Hf = h + fb + 0.65
        fig = plt.figure(figsize=(Wf, Hf))
        ax = fig.add_axes([0.25 / Wf, (fb + 0.1) / Hf, W / Wf, h / Hf]); ax.axis("off")
        t = ax.table(cellText=part or [[""] * len(header)], colLabels=header, cellLoc="right", colLoc="right",
                     colWidths=[c / W for c in colw], bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False); t.set_fontsize(8.5)
        for (i, j), c in t.get_celld().items():
            c.set_edgecolor("#cccccc"); c.set_linewidth(0.4)
            if j <= left: c.get_text().set_ha("left"); c.PAD = 0.04
            if i == 0: c.set_text_props(weight="bold"); c.set_facecolor(HEAD); continue
            if i - 1 < len(st):
                face, bold, col = st[i - 1][j]
                if face: c.set_facecolor(face)
                if bold: c.set_text_props(weight="bold")
                if col: c.get_text().set_color(col)
        more = f"  ({k // per_page + 1}/{(len(cells) - 1) // per_page + 1})" if len(cells) > per_page else ""
        fig.text(0.25 / Wf, (fb + 0.1 + h + 0.12) / Hf, title + more, fontsize=11, fontweight="bold", va="bottom")
        fig.text(0.25 / Wf, (fb - 0.05) / Hf, "\n".join(lines), fontsize=7.5, color="#555555", va="top", linespacing=1.3)
        pdf.savefig(fig); plt.close(fig)

def pdf_report(r, w, m, title, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    N = (None, False, None)
    with PdfPages(path) as pdf:
        # 1) comparison with the paper on the core counts the paper reports (16, and 56 for eps_sync)
        sel = (w.cores.isin([16, 56])).to_numpy()
        cw, cr = w[sel], r[sel]
        cells = [[str(v) for v in row] for row in cw.values]; style = []
        for (_, x), row in zip(cr.iterrows(), cells):
            d = abs(x["diff_%"]); s = [N] * 7
            if x.param.startswith("eps_step") and x.n < 56: s[5] = (None, False, GREY)
            elif np.isfinite(d): s[5] = (RED, True, None) if d > BAD_PCT else (YELLOW, False, None) if d > WARN_PCT else N
            if x.dvfs: s[6] = (RED, True, None)
            style.append(s)
        draw(pdf, f"{title}: comparison with the paper", list(w.columns), cells, style, [1.6, 0.7, 0.6, 0.85, 0.85, 0.85, 0.9],
             f"measured: median over repetitions;  difference = (measured − paper) / paper;  yellow {WARN_PCT:g}–{BAD_PCT:g} %, red > {BAD_PCT:g} %;  — = not in the paper\n"
             r"paper: the paper's campaign at the same core count; the paper's tables give $\varepsilon_{\mathrm{sync}}$ at 56 cores (at 16 it is below the telemetry resolution), "
             "the rest at 16 (grey = not compared);  DVFS = the firmware changed the operating point")
        # 2) every parameter per core count; red = operating point changed (DVFS) in a point the value was computed from
        for kind, name in (("eps_", "Energies"), ("t_", "Times")):
            q = r[r.param.str.startswith(kind)]
            if q.empty: continue
            ns = sorted(q.n.unique())
            cells, style = [], []
            for p in sorted(q.param.unique(), key=rank):
                sym, unit, k = paper_symbol(p); x = q[q.param == p].set_index("n")
                pt = x.paper_table.dropna().iloc[0] if "paper_table" in x and x.paper_table.notna().any() else np.nan
                row, s = [sym, unit, fmt(pt * k)], [N, N, (None, False, "#333333")]
                for n in ns:
                    if n in x.index:
                        row.append(fmt(x.value[n] * k)); s.append((RED, True, None) if x.dvfs[n] else N)
                    else: row.append(""); s.append(N)
                cells.append(row); style.append(s)
            draw(pdf, f"{title}: {name.lower()} per core count", ["parameter", "unit", "paper"] + [str(n) for n in ns], cells, style,
                 [1.5, 0.6, 0.65] + [0.62] * len(ns),
                 f"value in the unit of the column; median over repetitions;  paper: value from the paper's tables "
                 r"(16 cores, $\varepsilon_{\mathrm{sync}}$ 56)" + "\n"
                 f"red = the firmware changed the operating point (VCORE more than {V_DROP * 1000:.0f} mV below the idle kernel, or AICLK below nominal) "
                 "in one of the points the value was computed from")
        # 3) the operating point of every measured point: VCORE, and AICLK when it was lowered
        if m is not None and len(m) and "dvfs" in m:
            m = m.copy(); m["kernel"] = m.point.str.replace(r"_(n|[A-Z])\d+$", "", regex=True)
            m["dvfs"] = m.dvfs.astype(str).str.lower().isin(["true", "1"])
            nom = m.AICLK.max() if "AICLK" in m else np.nan
            def krank(k):
                head = ["base_k32", "lad_s0", "lad_c", "lad_cp", "lad_cp_abs"]
                return (head.index(k), "") if k in head else (5 if k.startswith("lad_") else 6 if k.startswith("opf_") else 7, k)
            cells, style = [], []
            for kname in sorted(m.kernel.unique(), key=krank):
                row, s = [kname], [N]
                for n in ns:
                    x = m[(m.kernel == kname) & (m.n == n)]
                    if not len(x): row.append(""); s.append(N); continue
                    v = f"{x.V.median() * 1000:.0f}"; clk = x.AICLK.median() if "AICLK" in x else np.nan
                    if np.isfinite(clk) and np.isfinite(nom) and clk < nom - 5: v += f" / {clk:.0f}"
                    row.append(v); s.append((RED, True, None) if x.dvfs.any() else N)
                cells.append(row); style.append(s)
            ns = sorted(m.n.unique())
            draw(pdf, f"{title}: operating point (VCORE mV / AICLK MHz)", ["point"] + [str(n) for n in ns], cells, style,
                 [1.6] + [0.62] * len(ns),
                 f"median over repetitions;  AICLK shown only when below nominal;  red = VCORE more than {V_DROP * 1000:.0f} mV below the idle kernel (base) or AICLK below nominal, "
                 "in at least one repetition", left=0)

def pdf_from_csv(a):
    """ttem.py pdf <run | params.csv>: rebuild params.pdf from an existing params.csv (and points.csv) without recomputing."""
    p = Path(a.target)
    if p.is_dir() or not p.exists(): p = find_run(a.target) / "results" / "params.csv"
    r = pd.read_csv(p); m = pd.read_csv(p.parent / "points.csv") if (p.parent / "points.csv").exists() else None
    if "paper_table" not in r: r["paper_table"] = np.nan
    table(r, p.parent, p.parent.parent.name if p.parent.name == "results" else p.parent.name, m); print(f"-> {p.parent}/params.pdf")

def paper_value(board, p, n):
    """The value of the same parameter in the paper's campaigns for n cores (NaN if the paper did not measure it)."""
    name = p.rsplit(" [", 1)[0]
    try:
        lad = pd.read_csv(REF / "r30_valid" / f"lad_tabela_{board}.csv")
        L = lambda c: float(lad[(lad.const == c) & (lad.n == n)].value.iloc[0])
        if "check" in name: return np.nan
        if name == "eps_step": return L("step")
        if name == "eps_unpack": return L("unpack")
        if name == "eps_pack": return L("pack")
        if name.startswith("eps_MAC"): return L(f"mac:{name.split()[1]}")
        if name.startswith("eps_"): op = name[4:]; return L(("sfpu:" if op in SFPU else "fpu:") + op)
        if name in ("t_unpack", "t_pack"):
            oc = pd.read_csv(REF / "r30_valid" / f"opcal_tabela_{board}.csv")
            return float(oc[(oc.op == name[2:]) & (oc.dst == "same") & (oc.cores == n)].t_op_ns_med.iloc[0])
        if name.startswith("t_step"):
            nm = {"lad_s0": "step", "lad_c": "unpack", "lad_cp": "pack"}[name.split()[1]]; return float(lad[(lad.const == nm) & (lad.n == n)].t_ns.iloc[0])
        if name == "t_sync":
            return paper_value(board, "t_step lad_cp", n) - max(paper_value(board, "t_unpack", n), paper_value(board, "t_pack", n))
        v = pd.read_csv(REF / "r30_obe" / f"valops_tabela_{board}.csv")
        if name.startswith("t_op matmul") and n == 16: return float(v[v.key == f"opf_matmul{name.split()[2]}"].t_A16.iloc[0])
        if name.startswith("t_") and n == 16: return float(v[v.key == f"opf_{name[2:]}"].t_A16.iloc[0])
    except (FileNotFoundError, IndexError, KeyError):
        pass
    return np.nan


# ============================================================================ cli
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("plan", "measure"):
        p = sp.add_parser(c); p.add_argument("--board", required=True, choices=["n300", "p100a"])
        p.add_argument("--op", required=True, help="add | add,exp,matmul | sfpu | fpu | all")
        p.add_argument("--cores", default="16,56", help="16,56 | 16-56 (every rectangular grid in the range) | all (= 16-56)"); p.add_argument("--reps", type=int, default=3)
        p.add_argument("--no-stages", action="store_true", help="skip the unpack/pack stage-time points")
        p.add_argument("--target", type=float, default=30.0, help="seconds per measured interval (default 30)")
        p.add_argument("--trim-ms", type=float, default=5000.0, help="telemetry ignored at both ends of the interval (default 5000: the n300 filter settles in ~4 s)")
        if c == "measure": p.add_argument("--host", required=True); p.add_argument("--no-watch", action="store_true")
    p = sp.add_parser("campaign"); p.add_argument("plan_file"); p.add_argument("--name", required=True)
    p.add_argument("--board", required=True, choices=["n300", "p100a"]); p.add_argument("--reps", type=int, default=3)
    p.add_argument("--target", type=float, default=30.0); p.add_argument("--trim-ms", type=float, default=5000.0)
    p.add_argument("--cold", action="store_true", help="cold board: 600 s idle instead of the warm-up")
    p.add_argument("--warmups", type=int, default=0, help="heated board: N consecutive warm-ups")
    p.add_argument("--host"); p.add_argument("--no-watch", action="store_true")
    sp.add_parser("status").add_argument("run")
    sp.add_parser("stop").add_argument("run")
    p = sp.add_parser("attach"); p.add_argument("run"); p.add_argument("--host", required=True); p.add_argument("--board", default="n300")
    p.add_argument("--no-watch", action="store_true")
    p = sp.add_parser("watch"); p.add_argument("run"); p.add_argument("--every", type=int, default=60)
    p = sp.add_parser("fetch"); p.add_argument("run")
    p.add_argument("--no-extract", action="store_true", help="only download, do not compute the parameters")
    p = sp.add_parser("start"); p.add_argument("run"); p.add_argument("--host", required=True); p.add_argument("--no-watch", action="store_true")
    sp.add_parser("pdf").add_argument("target", help="run name, run folder or a params.csv")
    p = sp.add_parser("extract"); p.add_argument("run", nargs="?"); p.add_argument("--board"); p.add_argument("--op"); p.add_argument("--data", nargs="*")
    p.add_argument("--beta-json", help="floor fit to use (pod_final_beta_<board>.json); default reference/r30_<board>/")
    p.add_argument("--out", help="output folder (default results/<board>_<op>_paper_data or <run>/results)")
    a = ap.parse_args()
    if a.cmd == "plan": write_plan(a)
    elif a.cmd == "campaign":
        d, man = write_campaign(a)
        if a.host: start(d, man, a.host, not a.no_watch)
    elif a.cmd == "measure": d, man = write_plan(a); start(d, man, a.host, not a.no_watch)
    elif a.cmd == "start": d = find_run(a.run); start(d, json.loads((d / "manifest.json").read_text()), a.host, not a.no_watch)
    elif a.cmd == "watch": watch(a)
    elif a.cmd == "stop": stop(a)
    elif a.cmd == "attach": attach(a)
    elif a.cmd == "pdf": pdf_from_csv(a)
    elif a.cmd == "status": status(a)
    elif a.cmd == "fetch": fetch(a)
    elif a.cmd == "extract":
        if not a.run and not (a.board and a.op and a.data): sys.exit("extract <run>   or   extract --board B --op OP --data DIR [DIR ...]")
        extract(a)
