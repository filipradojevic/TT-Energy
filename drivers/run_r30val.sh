#!/bin/bash
# r30 model validation (30 s intervals, 5 s trimmed at both ends) on kernels NOT used for any parameter (paper Sec. V, Fig. 5).
# Order: floor (floor power of THIS card today) -> binval (set A) -> ttnnval (set B) -> valn / valn1 (set N, 256 and 128 tiles
# per core) -> floor again. N passes per plan (paper: 3). Plans: plans/r30val/<plan>_plan_<board>.csv.
# Output: $WORK/r30val/<plan>/<board>/rep_<k>/<kernel>/<grid>/regular/...  Restartable (run_gap.sh skips finished points).
# Needs install_examples.sh (prim, ex2, ex3, ttnnop) on the measurement host.
#   Usage: nohup bash drivers/run_r30val.sh n300 3 > /dev/null 2>&1 &
# At the end every plan is summarised ($WORK/r30val/<plan>_<board>_sazetak.csv, drivers/sazmi_intervale.py) and the floor
# runs are re-read from the raw telemetry with shorter trims ($WORK/r30val/floor{,_end}_<board>_trim.csv, drivers/floor_trim.py);
# these small CSVs are all that 3_analyze.sh needs from the validation.
BOARD=${1:-n300}; N=${2:-3}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); . "$REPO/config.sh"
R=$WORK/r30val; P30=$PLANS/r30val; mkdir -p "$R"
L=$R/chain_r30val_$BOARD.log; log(){ echo "$(date '+%F %T') $*" | tee -a "$L"; }
export TARGET_S=${TARGET_S:-30} TRIM_MS=${TRIM_MS:-5000} AUTO_TIMEOUT=${AUTO_TIMEOUT:-300}
log "start board=$BOARD N=$N TARGET_S=$TARGET_S TRIM_MS=$TRIM_MS"
for P in floor binval ttnnval valn valn1; do
  OUT_OVERRIDE=$R/$P/$BOARD PLAN_OVERRIDE=$P30/${P}_plan_$BOARD.csv bash "$REPO/drivers/run_gap.sh" "$P" "$BOARD" "$N"; log "$P done"
done
OUT_OVERRIDE=$R/floor_end/$BOARD PLAN_OVERRIDE=$P30/floor_plan_$BOARD.csv bash "$REPO/drivers/run_gap.sh" floor_end "$BOARD" "$N"; log "floor_end done"
grep -h -E "PARAM MISMATCH|PROBE FAIL|FAIL |NO ITERS" "$R"/*/"$BOARD"/*.log 2>/dev/null | tee -a "$L"
for P in floor binval ttnnval valn valn1 floor_end; do
  python3 "$REPO/drivers/sazmi_intervale.py" "$R/$P/$BOARD" > "$R/${P}_${BOARD}_sazetak.csv"
done
for P in floor floor_end; do   # floor intervals are too short for the 5 s trim: power recomputed with 2 s / 1 s trim
  python3 "$REPO/drivers/floor_trim.py" "$R/$P/$BOARD" > "$R/${P}_${BOARD}_trim.csv"
done
log "CHAIN R30VAL DONE $BOARD"
