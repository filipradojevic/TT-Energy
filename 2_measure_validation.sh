#!/bin/bash
# Step 2: the validation measurements (paper Sec. V): kernels and TT-NN operations that were NOT used for any parameter.
#   bash 2_measure_validation.sh <n300|p100a> [passes, default 3]
# Run on the machine with the card, after install_examples.sh. About 10 h per board with 3 passes; restartable.
# Order: floor (constant power of this card today) -> binval (set A) -> ttnnval (set B) -> valn, valn1 (set N) -> floor again.
# Output: $WORK/r30val/ (config.sh; default data/r30val). The small summary CSVs written at the end
# (<plan>_<board>_sazetak.csv, floor{,_end}_<board>_trim.csv) are what 3_analyze.sh reads (VAL=... to point elsewhere).
set -eu
B=${1:?board: n300 | p100a}; N=${2:-3}
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/drivers/run_r30val.sh" "$B" "$N"
