#!/bin/bash
# GAP: merenja praznina u datasheet-u (D1 dubina bafera, R3 tile-ova po zahtevu, P3/S1 jezgro-jezgro, P4/S2 multicast).
# Plan: $PLANS/<name>_plan_<board>.csv  (kernel,app,grid,cores,args,env,check,probe_iters)
#   app   = dmcal | nocx (metal_example_<app>);  args = argumenti ispred broja iteracija (razmak);
#   env   = KEY=VAL razdvojeni razmakom;  check = KEY=VAL reci koje moraju biti u summary.txt (provera parametara).
# Protokol kao run_opf.sh: (0) JIT + proba -> iteracije za ~TARGET_S s; (1..N) reset, 10 s, zagrevanje, auto.py
# (telemetrija 50 Hz), PARAM MISMATCH provera, reset+retry na neuspeh.
# TARGET_S (default 4.5 s) and TRIM_MS (default 1.0 ms) set interval length and trim; r30 runs use TARGET_S=30 TRIM_MS=5000
# AUTO_TIMEOUT=<s> wraps auto.py in timeout (r30 validation: 300).
# Temperatura: COLD=1 (bez zagrevanja, COOL_S s mirovanja pre ponavljanja) ili WARMUPS=N (N zagrevanja zaredom).
set -u
NAME=$1; BOARD=$2; N=${3:-3}; TARGET_S=${TARGET_S:-4.5}
. "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"
WARM=$TTM/build_Release/programming_examples/metal_example_high_power_matmul
OUT=${OUT_OVERRIDE:-$BASE/$NAME/$BOARD}; PLAN=${PLAN_OVERRIDE:-$PLANS/${NAME}_plan_$BOARD.csv}
export TT_METAL_HOME=$TTM; unset POWER_CASE
mkdir -p "$OUT"; LOG=$OUT/$NAME.log; IT=$OUT/iters.csv
log(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
app(){ # $1=app $2=env $3=grid $4=args $5=iters ; plain run, timeout protects against a hang
  bash -lc "source '$ACT' && export TT_METAL_RUNTIME_ROOT='$TTM' TT_METAL_HOME='$TTM' && cd '$TTM' && env $2 HIGH_POWER_GRIDS=$3 timeout 120 '$TTM/build_Release/programming_examples/metal_example_$1' $4 $5" < /dev/null
}
measure(){ # $1=outdir $2=app $3=env $4=grid $5=args $6=iters
  env $3 HIGH_POWER_GRIDS=$4 ${AUTO_TIMEOUT:+timeout $AUTO_TIMEOUT} "$PY" "$TOOLS/auto.py" --telemetry-exe "$TEL" --telemetry-freq 50 \
    --app-exe "$TTM/build_Release/programming_examples/metal_example_$2" \
    --parser-script "$TOOLS/parser.py" --tt-venv-activate "$ACT" --tt-metal-root "$TTM" \
    --output-root "$1" --subdir regular --slot-ms 1 --trim-ms ${TRIM_MS:-1.0} --python-exe "$PY" --device-id 0 \
    --app-args $5 "$6" < /dev/null >>"$LOG" 2>&1
}
reset(){ # TTEM_RESET=0 skips tt-smi -r on hosts where board resets are not allowed or hang
  pkill -9 -f metal_example 2>/dev/null; sleep 2
  if [ "${TTEM_RESET:-1}" = 1 ]; then timeout 600 tt-smi -r < /dev/null >>"$LOG" 2>&1 || log "WARN tt-smi -r failed or timed out"; fi
  sleep ${1:-10}; }
check_ok(){ # every key=value of the plan's check column appears as a word in summary.txt (any order)
  local t; for t in $2; do grep -qwF -- "$t" "$1" 2>/dev/null || return 1; done; }
log "start GAP $NAME board=$BOARD host=$(hostname) N=$N plan=$(wc -l < "$PLAN") rows"
reset 10
[ -f "$IT" ] || echo "kernel,grid,per_iter_ms,iters" > "$IT"
tail -n +2 "$PLAN" | while IFS=, read -r kernel ap grid cores args envs check probe rest; do
  if grep -q "^$kernel,$grid," "$IT"; then continue; fi
  pi=$(app "$ap" "$envs" "$grid" "$args" 2 2>&1 | tee -a "$LOG" | awk '/Per-iteration:/{print $2}' | tail -1)   # JIT
  pi=$(app "$ap" "$envs" "$grid" "$args" "$probe" 2>&1 | tee -a "$LOG" | awk '/Per-iteration:/{print $2}' | tail -1)
  if [ -z "$pi" ]; then log "probe fail $kernel $grid -> reset+retry"; reset 15; pi=$(app "$ap" "$envs" "$grid" "$args" "$probe" 2>&1 | tee -a "$LOG" | awk '/Per-iteration:/{print $2}' | tail -1); fi
  [ -z "$pi" ] && { log "PROBE FAIL $kernel $grid"; reset 15; continue; }
  its=$(python3 -c "import math;print(max(2,math.ceil($TARGET_S/($pi/1000.0))))")
  echo "$kernel,$grid,$pi,$its" >> "$IT"; log "probe $kernel $grid per_iter=${pi}ms -> iters=$its"
done
for k in $(seq 1 "$N"); do
  log "=== $NAME repeat $k: reset + warm-up ==="
  reset 10
  if [ "${COLD:-0}" = "1" ]; then                    # cold board: no warm-up, idle cooling instead (floor at low chip temperature)
    log "cold: idle ${COOL_S:-600} s"; sleep "${COOL_S:-600}"
  else                                                # WARMUPS heavy matmul warm-ups in a row (default 1; more = hotter chip)
    for w in $(seq 1 "${WARMUPS:-1}"); do
      bash -lc "source '$ACT' && export TT_METAL_RUNTIME_ROOT='$TTM' TT_METAL_HOME='$TTM' && cd '$TTM' && POWER_CASE=0 HIGH_POWER_OP=matmul '$WARM' 1024 2048 2048 339" < /dev/null > "$OUT/rep_${k}_warmup.txt" 2>&1
    done
  fi
  tail -n +2 "$PLAN" | while IFS=, read -r kernel ap grid cores args envs check probe rest; do
    D=$OUT/rep_$k/$kernel/$grid
    if [ -f "$D/regular/program_intervals.csv" ]; then log "skip $kernel $grid rep $k"; continue; fi
    iters=$(awk -F, -v a="$kernel" -v g="$grid" '$1==a && $2==g {print $4}' "$IT" | tail -1)
    [ -z "$iters" ] && { log "NO ITERS $kernel $grid"; continue; }
    mkdir -p "$D"; echo "app=$ap env=$envs args=$args iters=$iters grid=$grid cores=$cores" > "$D/run.txt"
    log "measure $kernel grid=$grid cores=$cores iters=$iters rep $k"
    measure "$D" "$ap" "$envs" "$grid" "$args" "$iters" || log "WARN exit $?"
    if [ ! -f "$D/regular/program_intervals.csv" ]; then
      log "retry after board reset: $kernel $grid rep $k"; reset 15
      rm -rf "$D/regular"; measure "$D" "$ap" "$envs" "$grid" "$args" "$iters" || log "WARN exit $?"
    fi
    check_ok "$D/regular/summary.txt" "$check" || log "PARAM MISMATCH $kernel $grid: expected '$check'"
    [ -f "$D/regular/program_intervals.csv" ] && log "ok $kernel $grid rep $k" || log "FAIL $kernel $grid rep $k"
  done
done
log "done GAP $NAME board=$BOARD"
