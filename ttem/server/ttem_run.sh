#!/bin/bash
# ttem_run.sh: one measurement run, everything inside one run folder.
#   Usage (on the server):  bash ttem_run.sh <run folder>
#   The run folder is created by ttem.py on the workstation and holds:
#     plan.csv     point,app,grid,cores,args,env,check,probe_iters   (one row = one point = one kernel variant on one core grid)
#     run.conf     REPS=3  TARGET_S=30  TRIM_MS=5000  [COLD=1 COOL_S=600 | WARMUPS=N]   (ttem.py writes TARGET_S, TRIM_MS)
#   The driver writes into the same folder:
#     log.txt                    every step with a time stamp
#     iters.csv                  point,grid,per_iter_ms,iters   (from the probe, so that one point runs about TARGET_S seconds)
#     status.csv                 point,grid,rep,status,time      (ok | fail | mismatch)
#     rep_<k>/<point>/<grid>/run.txt               parameters of the point (app, iters, cores, env)
#     rep_<k>/<point>/<grid>/regular/              TT-Ember output: program_intervals.csv, telemetry.txt, summary.txt
#     DONE                       written at the end
# Protocol (same as the paper, run_gap.sh / run_opf.sh):
#   start: waits until the card is free (another ttem run in progress = queue)
#   phase 0: board reset (tt-smi -r), 10 s; per point one JIT run (2 iterations) and one probe -> iterations
#   repetition k = 1..REPS: reset, 10 s, one heavy-matmul warm-up (or COLD / WARMUPS), then every point:
#     TT-Ember auto.py (UMD telemetry 50 Hz + the program) -> parser.py; on failure reset and one retry;
#     "check" must appear in summary.txt, otherwise status "mismatch" (the program did not get the intended variant).
# A point that already has program_intervals.csv is skipped, so a stopped run can simply be started again.
set -u
RUN=$(cd "${1:?run folder}" && pwd); cd "$RUN" || exit 1
REPS=3; TARGET_S=4.5; TRIM_MS=1.0; COLD=0; COOL_S=600; WARMUPS=1
[ -f run.conf ] && . ./run.conf
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); [ -f "$HERE/site.conf" ] && . "$HERE/site.conf"   # written by ttem.py start
TTM=${TT_METAL_HOME:?set TT_METAL_HOME (server_env in ttem.conf.json)}; TOOLS=${TT_EMBER_DIR:?set TT_EMBER_DIR}
VENV=${TT_EMBER_VENV:-$HOME/tt-ember-venv}; PY=$VENV/bin/python; ACT=$VENV/bin/activate; TEL=$TTM/build_Release/tools/umd/telemetry
EX=$TTM/build_Release/programming_examples; WARM=$EX/metal_example_high_power_matmul
export TT_METAL_HOME=$TTM; unset POWER_CASE
LOG=$RUN/log.txt; IT=$RUN/iters.csv; ST=$RUN/status.csv
log(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
app(){ # $1=app $2=env $3=grid $4=args $5=iters : plain run of the program, no telemetry
  bash -lc "source '$ACT' && export TT_METAL_RUNTIME_ROOT='$TTM' TT_METAL_HOME='$TTM' && cd '$TTM' && env $2 HIGH_POWER_GRIDS=$3 timeout 120 '$EX/metal_example_$1' $4 $5" < /dev/null
}
measure(){ # $1=outdir $2=app $3=env $4=grid $5=args $6=iters : one TT-Ember measurement
  env $3 HIGH_POWER_GRIDS=$4 timeout 300 "$PY" "$TOOLS/auto.py" --telemetry-exe "$TEL" --telemetry-freq 50 \
    --app-exe "$EX/metal_example_$2" --parser-script "$TOOLS/parser.py" --tt-venv-activate "$ACT" --tt-metal-root "$TTM" \
    --output-root "$1" --subdir regular --slot-ms 1 --trim-ms "$TRIM_MS" --python-exe "$PY" --device-id 0 \
    --app-args $5 "$6" < /dev/null >>"$LOG" 2>&1
}
probe_run(){ # $1=app $2=env $3=grid $4=args $5=iters : run once, print the run time in s from the program's Start/End time (us)
  local out; out=$(app "$1" "$2" "$3" "$4" "$5" 2>&1); printf '%s\n' "$out" >> "$LOG"
  printf '%s\n' "$out" | python3 -c "
import sys, re, datetime as d
s = sys.stdin.read(); a = re.findall(r'Start time:\s+(\S+ \S+)', s); b = re.findall(r'End time:\s+(\S+ \S+)', s)
print((d.datetime.fromisoformat(b[-1]) - d.datetime.fromisoformat(a[-1])).total_seconds() if a and b else '')"
}
check_ok(){ # every key=value of the plan's check column appears as a word in the program's banner (any order)
  local t; for t in $2; do grep -qwF -- "$t" "$1" 2>/dev/null || return 1; done; }
reset(){ # TTEM_RESET=0 (server_env) skips tt-smi -r on hosts where board resets are not allowed or hang
  pkill -9 -f metal_example 2>/dev/null; sleep 2
  if [ "${TTEM_RESET:-1}" = 1 ]; then timeout 600 tt-smi -r < /dev/null >>"$LOG" 2>&1 || log "WARN tt-smi -r failed or timed out"; fi
  sleep "${1:-10}"; }
rows(){ tail -n +2 plan.csv | tr -d '\r' | grep -v '^\s*$'; }   # tolerate CRLF plans (edited on Windows)

# ---- wait in line while the card is busy (another ttem run holds the lock, or a program / old driver is running)
exec 9>"$HERE/../.card.lock"            # one lock per ttem folder on the host
if ! flock -n 9; then log "card busy with another ttem run: waiting in line"; flock 9; fi
while pgrep -f "metal_example_" >/dev/null || pgrep -f "run_gap.sh|run_opf.sh|run_opcal.sh|run_dmcal.sh" >/dev/null; do
  log "a program or old driver is using the card: waiting 60 s"; sleep 60
done
log "start run=$(basename "$RUN") host=$(hostname) points=$(rows | wc -l) REPS=$REPS TARGET_S=$TARGET_S TRIM_MS=$TRIM_MS COLD=$COLD WARMUPS=$WARMUPS"
log "KMD $(cat /sys/module/tenstorrent/version 2>/dev/null)"
[ -f "$IT" ] || echo "point,grid,per_iter_ms,iters" > "$IT"
[ -f "$ST" ] || echo "point,grid,rep,status,time" > "$ST"

# ---- phase 0: JIT + probe -> iterations for about TARGET_S seconds
reset 10
rows | while IFS=, read -r point ap grid cores args envs check probe rest; do
  grep -q "^$point,$grid," "$IT" && continue
  if ! grep -qxF "$envs" "$RUN/.jit_envs" 2>/dev/null; then              # JIT build, once per kernel variant (cache is shared by grids)
    app "$ap" "$envs" 2x2 "$args" 2 >>"$LOG" 2>&1 && echo "$envs" >> "$RUN/.jit_envs"
  fi
  # probe: run the program with more and more iterations (x8) until one run takes at least 2 s, then take the slope
  # between the last two runs; the slope removes the fixed start-up time (~0.3 s, noisy) that a single short probe spreads
  # over its iterations (it made fast kernels run far shorter than TARGET_S)
  n=$probe; pn=""; pt=""; its=""; slope=""; fixed=""
  for attempt in 1 2 3 4 5 6 7; do
    tt=$(probe_run "$ap" "$envs" "$grid" "$args" "$n")
    if [ -z "$tt" ]; then log "probe fail $point $grid n=$n -> reset + retry"; reset 15
      tt=$(probe_run "$ap" "$envs" "$grid" "$args" "$n"); fi
    [ -z "$tt" ] && break
    long=$(python3 -c "print(1 if $tt >= 2.0 else 0)")
    if [ "$long" = 1 ] && [ -n "$pn" ]; then
      read -r its slope fixed <<< "$(python3 -c "
import math
n1, t1, n2, t2 = $pn, $pt, $n, $tt
s = (t2 - t1) / (n2 - n1) if n2 > n1 else 0.0
if s <= 0: s = t2 / n2                  # noisy slope: fall back to the long run alone (slightly shorter interval)
c = max(0.0, t2 - n2 * s)
print(max(2, math.ceil(max($TARGET_S - c, 1.0) / s)), round(s * 1000.0, 6), round(c, 3))")"
      break
    fi
    pn=$n; pt=$tt
    if [ "$long" = 1 ]; then n=$((n * 2)); else n=$((n * 8)); fi
  done
  [ -z "$its" ] && { log "PROBE FAIL $point $grid"; reset 15; continue; }
  echo "$point,$grid,$slope,$its" >> "$IT"; log "probe $point $grid last runs n=$pn ${pt}s, n=$n ${tt}s -> slope=${slope} ms fixed=${fixed} s -> iters=$its"
done
log "firmware: $(grep -o -m1 'firmware bundle version: [0-9.]*' "$LOG")"     # reported by UMD in the runs above

# ---- repetitions
for k in $(seq 1 "$REPS"); do
  log "=== repetition $k: reset + warm-up ==="
  reset 10
  if [ "$COLD" = "1" ]; then log "cold board: idle $COOL_S s"; sleep "$COOL_S"
  else for w in $(seq 1 "$WARMUPS"); do
    bash -lc "source '$ACT' && export TT_METAL_RUNTIME_ROOT='$TTM' TT_METAL_HOME='$TTM' && cd '$TTM' && POWER_CASE=0 HIGH_POWER_OP=matmul '$WARM' 1024 2048 2048 339" < /dev/null > "$RUN/rep_${k}_warmup.txt" 2>&1
  done; fi
  rows | while IFS=, read -r point ap grid cores args envs check probe rest; do
    D=$RUN/rep_$k/$point/$grid
    [ -f "$D/regular/program_intervals.csv" ] && { log "skip $point $grid rep $k (already measured)"; continue; }
    iters=$(awk -F, -v a="$point" -v g="$grid" '$1==a && $2==g {print $4}' "$IT" | tail -1)
    [ -z "$iters" ] && { log "NO ITERS $point $grid"; echo "$point,$grid,$k,fail,$(date +%T)" >> "$ST"; continue; }
    mkdir -p "$D"; echo "app=$ap iters=$iters grid=$grid cores=$cores args=${args// /x} $envs" > "$D/run.txt"
    log "measure $point grid=$grid cores=$cores iters=$iters rep $k"
    measure "$D" "$ap" "$envs" "$grid" "$args" "$iters" || log "WARN exit $?"
    if [ ! -f "$D/regular/program_intervals.csv" ]; then
      log "retry after board reset: $point $grid rep $k"; reset 15
      rm -rf "$D/regular"; measure "$D" "$ap" "$envs" "$grid" "$args" "$iters" || log "WARN exit $?"
    fi
    s=ok
    [ -f "$D/regular/program_intervals.csv" ] || s=fail
    [ "$s" = ok ] && ! check_ok "$D/regular/summary.txt" "$check" && { s=mismatch; log "PARAM MISMATCH $point $grid: expected '$check'"; }
    echo "$point,$grid,$k,$s,$(date +%T)" >> "$ST"; log "$s $point $grid rep $k"
  done
done
log "done run=$(basename "$RUN") ok=$(grep -c ',ok,' "$ST") fail=$(grep -c ',fail,' "$ST") mismatch=$(grep -c ',mismatch,' "$ST")"
date '+%F %T' > "$RUN/DONE"
