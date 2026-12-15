#!/bin/bash
# Step 3: platform parameters, figures and model validation from your measurements (steps 1 and 2). No card needed.
#
#   bash 3_analyze.sh [stage ...]        stages: params figures validation compare   (default: all, in this order)
#
#   RUNS  parameter runs of step 1: <RUNS>/<board>/<time>_<campaign>/   (default: ttem/runs)
#   VAL   validation summaries of step 2: <VAL>/<plan>_<board>_sazetak.csv, floor{,_end}_<board>_trim.csv   (default: data/r30val)
#   OUT   work folder (default: out); it is deleted and rebuilt by the "params" stage
# Both boards (n300 and p100a) are needed: the figures, the DRAM energy fit and the validation scripts use both.
# For every campaign the newest run folder <time>_<campaign> in RUNS/<board>/ is used.
#
# The analysis scripts in analysis/ use paths relative to their own folder; this driver rebuilds the folder layout they
# were written for, with links to your measurements:
#   $OUT/ttem/runs/<board>            -> $RUNS/<board>
#   $OUT/data/r30val                  -> $VAL
#   $OUT/validacija/*.csv             <- analysis/fixed_inputs     tables of the earlier 4.5 s campaigns (see README)
#   $OUT/validacija/<folder>/         <- analysis/<folder>/        the scripts, run in place
# Folder names (Serbian, as in the original work): validacija = validation, r30 = 30 s intervals, obe = both boards,
# r30_valid = model validation, slepa_predikcija = blind prediction.
set -eu
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
abs(){ (cd "$1" 2>/dev/null && pwd) || echo "$1"; }
RUNS=$(abs "${RUNS:-$REPO/ttem/runs}"); VAL=$(abs "${VAL:-$REPO/data/r30val}"); OUT=${OUT:-$REPO/out}
SC=$REPO/analysis; V=$OUT/validacija
export PYTHONPATH=$SC/lib${PYTHONPATH:+:$PYTHONPATH} MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
PY=${PYTHON:-python3}
STAGES=${*:-params figures validation compare}
say(){ echo; echo "===== $*"; }

run(){   # run(<board>.<campaign>) -> newest run folder of that campaign, relative to $RUNS/<board>/ (dmcal: first pass, rep_1)
  local b=${1%%.*} c=${1#*.} d
  case $c in all) c=all_n16 ;; add56) c=add_n56 ;; esac
  d=$(cd "$RUNS/$b" && ls -d *_"$c" 2>/dev/null | sort | tail -1)
  [ -n "$d" ] || { echo "no run *_$c in $RUNS/$b" >&2; exit 1; }
  [ "$c" = dmcal ] && echo "$d/rep_1" || echo "$d"
}

stage_params(){
  [ -d "$RUNS/n300" ] && [ -d "$RUNS/p100a" ] || { echo "no parameter runs in $RUNS/<n300|p100a> (step 1; set RUNS=...)"; exit 1; }
  [ -f "$VAL/floor_n300_trim.csv" ] && [ -f "$VAL/floor_p100a_trim.csv" ] || { echo "no validation summaries in $VAL (step 2; set VAL=...)"; exit 1; }
  say "layout: $OUT  (runs: $RUNS, validation: $VAL)"
  rm -rf "$OUT"; mkdir -p "$OUT/ttem/runs" "$OUT/data" "$V"
  for b in n300 p100a; do ln -s "$RUNS/$b" "$OUT/ttem/runs/$b"; done
  ln -s "$VAL" "$OUT/data/r30val"
  cp "$SC"/fixed_inputs/*.csv "$V/"
  for f in r30_n300 r30_p100a r30_obe r30_valid slepa_predikcija; do mkdir -p "$V/$f"; cp -R "$SC/$f/." "$V/$f/"; done
  for b in n300 p100a; do
    d=$V/r30_$b/data30; mkdir -p "$d/gap/gapc2c" "$d/gap/gapmc" "$V/r30_$b/slike_calib"
    for c in pod pod2c pod2h noc2 dmcal dmcal_rand; do mkdir -p "$d/$c"; ln -s "$RUNS/$b/$(run $b.$c)" "$d/$c/$b"; done
    for c in gapc2c gapmc; do ln -s "$RUNS/$b/$(run $b.$c)" "$d/gap/$c/$b"; done
  done

  say "p100a: constant power, DRAM, core-to-core, multicast (analysis/r30_p100a)"
  cd "$V/r30_p100a"
  $PY pod_final.py p100a                      # a(n), beta           -> pod_final_p100a.csv, pod_final_beta_p100a.json, pod_all_runs_p100a.csv
  cp pod_final_beta_p100a.json pod_final_beta.json
  $PY dmcal_analiza.py > dmcal_out.txt        # tau_r, tau_w, k_copy -> dmcal_tabela_p100a.csv
  $PY dmcal_rand_analiza.py > dmcal_rand_out.txt   # second DRAM campaign (random data) -> dmcal_rand_tabela_p100a.csv (not used by the paper)
  $PY gap_analiza.py data30/gap > gap_out.txt # tau_c2c, tau_mc,data, t_sig -> gap_tabela_p100a.csv
  $PY noc2_analiza.py                         # eps_c2c, eps_mc      -> noc2_tabela_p100a.csv
  $PY eps_dram_p100a_dmcal.py                 # eps_r, eps_w (Table VI) from dmcal -> eps_dram_po_n.csv
  mv eps_dram_po_n.csv eps_dram_po_n_dmcal_p100a.csv

  say "n300: constant power, DRAM, core-to-core, multicast (analysis/r30_n300)"
  cd "$V/r30_n300"
  $PY pod_final.py n300
  cp pod_final_beta_n300.json pod_final_beta.json
  $PY dmcal_analiza.py > dmcal_out.txt
  $PY dmcal_rand_analiza.py > dmcal_rand_out.txt   # eps_r, eps_w of the n300 come from this campaign
  $PY gap_analiza.py data30/gap > gap_out.txt
  $PY noc2_analiza.py
  cp ../r30_p100a/dmcal_tabela_p100a.csv ../r30_p100a/pod_final_beta_p100a.json .   # eps_dram_po_n.py also fits the p100a rows
  $PY eps_dram_po_n.py                        # eps_r, eps_w (Table VI)  -> eps_dram_po_n.csv (n300 rows)

  say "compute parameters: ttem extract of the 16-core and 56-core runs with the r30 floor fit"
  for b in n300 p100a; do
    [ $b = n300 ] && dst=$V/r30_obe && pre=params_n300_ || { dst=$V/r30_p100a; pre=params_; }
    for x in all add56; do
      op=$([ $x = all ] && echo all || echo add); nm=$([ $x = all ] && echo all_n16 || echo add_n56)
      $PY "$REPO/ttem/ttem.py" extract --board $b --op $op --data "$RUNS/$b/$(run $b.$x)" \
          --beta-json "$V/r30_$b/pod_final_beta_$b.json" --out "$OUT/ttem_extract/${b}_$nm" > "$OUT/ttem_extract_${b}_$nm.log"
      cp "$OUT/ttem_extract/${b}_$nm/params.csv" "$dst/${pre}${nm}_beta_novi.csv"
    done
  done

  say "both boards: tables of the compute parameters (analysis/r30_obe)"
  cd "$V/r30_obe"
  for b in n300 p100a; do for f in pod_final_$b.csv pod_final_beta_$b.json pod_all_runs_$b.csv dmcal_tabela_$b.csv gap_tabela_$b.csv; do
    ln -s ../r30_$b/$f $f; done; done
  $PY tabele_iz_ttem_n300.py                  # -> lad_tabela_n300.csv (eps), valops_tabela_n300.csv (t_op), gelu2_tabela_n300.csv
  $PY tabele_iz_ttem_p100a.py

  say "stationarity of the measured windows and agreement of the three passes (analysis/r30_<b>/stacionarnost)"
  for b in n300 p100a; do (cd "$V/r30_$b/stacionarnost" && $PY stacionarnost.py > stacionarnost_out.txt); done
}

stage_figures(){
  say "Figs. 3-5 (analysis/r30_obe) -> $V/r30_obe/fig"
  cd "$V/r30_obe"; mkdir -p fig
  $PY slika_floor_whbh_compact.py             # Fig. 3  k_floor_whbh_compact.pdf
  $PY slika_dm_whbh_kompakt.py                # Fig. 4  k_dm_whbh.pdf
  $PY slika_ops2_whbh_cyc.py                  # Fig. 5  k_ops_whbh_cyc.pdf
}

stage_validation(){
  say "validation: parameter tables in the format of the predictors (analysis/r30_valid)"
  cd "$V/r30_valid"
  for b in n300 p100a; do
    for f in pod_final_$b.csv pod_final_beta_$b.json dmcal_tabela_$b.csv gap_tabela_$b.csv; do cp ../r30_$b/$f .; done
    cp ../r30_obe/valops_tabela_$b.csv .; cp ../sync_tabela_$b.csv ../ttovh_${b}_sazetak.csv .
  done
  $PY napravi_tabele_r30.py                   # -> lad_tabela_<b>.csv, opcal_tabela_<b>.csv, gelu2_tabela_<b>.csv, tabele_r30_log.txt
  say "validation: predictions (sets A, B: provera_v2; set N: provera_n; set A with k_copy(2:1): predikcija_k21)"
  for b in n300 p100a; do $PY provera_v2.py predict $b; $PY provera_n.py predict $b > provera_n_predict_$b.txt; done
  $PY predikcija_k21.py
  say "validation: comparison with the measurements (poredi_r30val_final.py)"
  $PY poredi_r30val_final.py > poredi_r30val_final_out.txt
  say "blind prediction (analysis/slepa_predikcija) and its comparison (poredi_slepa.py) -> Fig. 6"
  (cd ../slepa_predikcija && $PY slepa_A.py && $PY slepa_BN.py)
  $PY poredi_slepa.py > poredi_slepa_out.txt
  $PY slika_validacija_kompakt.py             # Fig. 6  k_validacija_kompakt.pdf
}

stage_compare(){ say "comparison with the paper's results (reference/)"; $PY "$REPO/analysis/compare_reference.py" "$REPO/reference" "$V"; }

for s in $STAGES; do "stage_$s"; done
