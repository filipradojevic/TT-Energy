#!/usr/bin/env python3
"""Start several ttem runs one after another on one server, in the given order (one chain, one card lock at a time).
    python3 ttem_chain.py --host my-n300 <run> [<run> ...]
Each run folder (plan.csv, run.conf, manifest.json) is uploaded, then one background job runs ttem_run.sh on every run in turn.
Progress per run: python3 ttem.py status <run>;  the chain log: <server ttem dir>/chain_<time>.log"""
import argparse, datetime, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ttem

ap = argparse.ArgumentParser(); ap.add_argument("--host", required=True); ap.add_argument("runs", nargs="*")
ap.add_argument("--stop", action="store_true", help="stop the running chain (and its driver and program) and reset the card")
ap.add_argument("--reprobe", action="store_true", help="delete the probe results (iters.csv) of the given runs on the server before starting")
a = ap.parse_args()
if a.stop:
    # patterns start with [x] so that pkill does not match the remote shell that runs this very command
    r = ttem.ssh(a.host, "pkill -f '[b]ash -c echo .*ttem/runs/'; sleep 1; pkill -f '[t]tem_run.sh'; sleep 1; pkill -f '[e]mber-tools-sweep/auto.py'; "
                         "pkill -9 -f '[m]etal_example_'; pkill -f '[t]ools/umd/telemetry'; sleep 2; tt-smi -r > /dev/null 2>&1; "
                         "ps -eo pid,args | grep -v \"^ *$$ \" | grep -E '[t]tem_run|[m]etal_example_|[a]uto.py|[u]md/telemetry' || echo 'nothing running on the card'")
    sys.exit(print(r.stdout.decode().strip() or r.stderr.decode().strip()))
if not a.runs: sys.exit("give the runs to start")
r = ttem.ssh(a.host, f"mkdir -p {ttem.SRV}/bin && cat > {ttem.SRV}/bin/.ttem_run.sh.$$ && mv {ttem.SRV}/bin/.ttem_run.sh.$$ {ttem.SRV}/bin/ttem_run.sh",
             stdin=(ttem.HERE / "server/ttem_run.sh").read_bytes())
if r.returncode: sys.exit(f"upload of the driver failed: {r.stderr.decode()}")
# artifact: paths on the host (server_env of ttem.conf.json), as in ttem.start()
r = ttem.ssh(a.host, f"cat > {ttem.SRV}/bin/site.conf", stdin=ttem.site_conf(a.host))
if r.returncode: sys.exit(f"upload of site.conf failed: {r.stderr.decode()}")
dirs = []
for run in a.runs:
    d = ttem.find_run(run); man = json.loads((d / "manifest.json").read_text()); man["host"] = a.host
    man["server_dir"] = f"{ttem.SRV}/runs/{man['board']}/{man['run']}"   # from the settings in force at start (plans may be written before ttem.conf.json)
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    tar = subprocess.run(["tar", "cf", "-", "-C", str(d), "plan.csv", "run.conf", "manifest.json"], capture_output=True,
                         env={**os.environ, "COPYFILE_DISABLE": "1"}).stdout
    if a.reprobe: ttem.ssh(a.host, f"rm -f {man['server_dir']}/iters.csv")
    r = ttem.ssh(a.host, f"mkdir -p {man['server_dir']} && tar xf - -C {man['server_dir']}", stdin=tar)
    if r.returncode: sys.exit(f"upload of {run} failed: {r.stderr.decode()}")
    dirs.append(man["server_dir"]); print(f"uploaded {run}")
log = f"{ttem.SRV}/chain_{datetime.datetime.now():%Y%m%d_%H%M}.log"
loop = "; ".join(f"echo \"$(date +%F_%T) start {x}\" >> {log}; bash {ttem.SRV}/bin/ttem_run.sh {x} > {x}/nohup.txt 2>&1" for x in dirs)
r = ttem.ssh(a.host, f"(setsid nohup bash -c '{loop}; echo \"$(date +%F_%T) chain done\" >> {log}' > /dev/null 2>&1 < /dev/null &); sleep 3; cat {log}")
print(r.stdout.decode().strip() or r.stderr.decode().strip())
print(f"\nchain started on {a.host}: {len(dirs)} runs in this order; log {log}")
