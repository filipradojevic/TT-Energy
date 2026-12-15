#!/bin/bash
# Step 1: the ten measurement runs behind the paper's platform parameters, for one board, with ttem (30 s intervals, 5 s trim).
#   bash 1_measure_params.sh <n300|p100a>                write the ten run folders (ttem/runs/<board>/<time>_<name>) and stop
#   bash 1_measure_params.sh <n300|p100a> <host>         ... and start them one after another on <host> (ttem/ttem_chain.py)
# <host> is "local" (the machine with the card) or a host of ttem/ttem.conf.json. The plans reproduce, byte for byte, the
# plan.csv / run.conf of the paper's runs (checked). About 18 h (n300) / 19 h (p100a) of measurement in total.
# ttem copies the finished runs back to ttem/runs/<board>/, which is where 3_analyze.sh looks for them (RUNS=... to change).
set -eu
B=${1:?board: n300 | p100a}; HOST=${2:-}
R=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); T="python3 $R/ttem/ttem.py"; P=$R/plans
before=$(ls -d "$R"/ttem/runs/$B/* 2>/dev/null || true)
$T plan --board $B --op all --cores 16                                     # all_n16: every Fig. 5 operation + stage times, 16 cores
if [ $B = n300 ]; then $T plan --board $B --op add --cores 56 --no-stages; else $T plan --board $B --op add --cores 56; fi   # add_n56: eps_sync
$T campaign $P/pod_plan_$B.csv        --name pod        --board $B --reps 3              # constant power, warm board
$T campaign $P/pod2c_plan_$B.csv      --name pod2c      --board $B --reps 1 --cold       # cold board (600 s idle)
$T campaign $P/pod2h_plan_$B.csv      --name pod2h      --board $B --reps 1 --warmups 6  # heated board
$T campaign $P/dmcal_plan_$B.csv      --name dmcal      --board $B --reps 1              # tau_r, tau_w, k_copy (eps_r, eps_w of the p100a)
$T campaign $P/dmcal_rand_plan_$B.csv --name dmcal_rand --board $B --reps 2              # eps_r, eps_w of the n300
$T campaign $P/noc2_plan_$B.csv       --name noc2       --board $B --reps 3              # eps_c2c, eps_mc
$T campaign $P/gapc2c_plan_$B.csv     --name gapc2c     --board $B --reps 3              # tau_c2c
$T campaign $P/gapmc_plan_$B.csv      --name gapmc      --board $B --reps 3              # tau_mc,data, t_sig
new=$(ls -d "$R"/ttem/runs/$B/* | grep -vxF "$before" | xargs -n1 basename)
echo "run folders:"; echo "$new"
[ -n "$HOST" ] && python3 "$R/ttem/ttem_chain.py" --host "$HOST" $new || echo "start them with: python3 ttem/ttem_chain.py --host <host> <runs>"
