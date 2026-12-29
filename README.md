# Component-level energy analysis of Tenstorrent accelerators: replication package

Measurement programs, measurement plans and analysis of the paper *Component-Level Energy Analysis of Spatial AI
Accelerators: A Tenstorrent Case Study* (Wormhole n300, Blackhole p100a). With one n300 and one p100a you can repeat every
measurement of the paper, extract the platform parameters (Tables 4-6, Figs. 3-5), run the model validation (Sec. 5.4,
Fig. 6), and compare your results with ours (`reference/`).

```
1_measure_params.sh      step 1: the ten parameter campaigns of one board (ttem, 30 s intervals)      ~18 h per board
2_measure_validation.sh  step 2: the validation measurements of one board (sets A, B, N)                ~10 h per board
3_analyze.sh             step 3: parameters, figures, validation, comparison with reference/ (no card)  ~1.5 min

examples/        measurement programs (TT-Metal programming examples): prim, floorx, dmcal, nocx, high_power_matmul, ex2, ex3,
                 ttnnop (one TT-NN operation as a workload)
install_examples.sh   copies examples/ into a tt-metal checkout and builds them
patches/         our changes to high_power_matmul (warm-up kernel), relative to the version we started from
ttem/            measurement tool: plan -> run on the card host -> fetch -> extract (used by step 1)
plans/           measurement plans per campaign and board; plans/r30val/ = validation plans (step 2)
drivers/         validation chain (run_r30val.sh -> run_gap.sh), interval summaries, floor re-trim
third_party/     TT-Ember auto.py and parser.py (telemetry capture), the version used for the paper, unchanged
analysis/        extraction, validation and figure scripts called by 3_analyze.sh; fixed_inputs/ (see below)
reference/       our results: parameter tables, predictions, validation comparisons, figure PDFs of the paper
                 (our raw measurements and the complete step-3 output are on branch `results`)
config.sh        paths on the card host (tt-metal, TT-Ember, venv, output)
```

## Tested setup

| | n300 | p100a |
|---|---|---|
| firmware bundle | 19.12.0 | 19.12.0 |
| kernel-mode driver | 2.9.0 | 2.9.0 |
| AICLK, VCORE at 16 cores | 1000 MHz, about 0.90 V | 1350 MHz, about 0.82 V |
| analysis host | Python 3.9, numpy, pandas, matplotlib | |

TT-Metal: the exact commit of the measurement builds was not recorded. The validation build dates from 17 Oct 2026;
the closest known commit is `9035107be4` (tt-metal main, 15 Oct 2026), to which the submodule `third_party/tt-metal`
is pinned. The matmul program configuration of validation
set B (p100a) was derived from `create_simple_matmul_program_config` of commit `1dca802d33`. The telemetry (TDC, VCORE,
T_chip) comes from the ARC firmware, refreshed about every 100 ms; another firmware can change both the refresh and
the constant power of the board.

Check on hardware (15 Dec 2026, one point per plan, 10 s intervals): (1) on the n300 of our campaigns, a fresh clone of
the pinned tt-metal, `./build_metal.sh` (28 min), `install_examples.sh` (1.5 min) and the base and `lad` points through
`ttem` with board resets gave the powers of our campaign exactly and its iteration times within 1 %; (2) on an n300 in
another lab with its existing builds (`TTEM_RESET=0`), step 1 (base, dmcal, gapmc, noc2, pod) and step 2 (floor, set A,
B, N, floor) gave our iteration times within 0.7 % and powers within 1 W.

## Setup (on the machine with the card)

Needed: a Linux machine with an n300 or p100a (firmware 19.12.0 for the closest match), `tt-smi` in `PATH`, and the card
not used by anyone else during a run (every pass resets it); on hosts where `tt-smi -r` is not allowed or hangs, set `"TTEM_RESET": "0"` in `server_env` (a deviation from our protocol). No account, host name or path of ours is needed.

1. Build tt-metal: `git submodule update --init --recursive third_party/tt-metal`, then `./build_metal.sh` in it
   (gives `build_Release/`, including `tools/umd/telemetry`). An existing checkout works too (step 3).
2. Python venv for TT-Ember: tt-metal's `./create_venv.sh`, then `pip install numpy pandas matplotlib` into it.
3. Paths, if they differ from the defaults (the built submodule, else `~/tt-metal`; `~/tt-ember-venv`):
   `export TT_METAL_HOME=/path/to/tt-metal TT_EMBER_VENV=/path/to/venv` (or edit `config.sh`).
4. `bash install_examples.sh` (adds the programs to `tt_metal/programming_examples`, builds them, installs the
   `ttnnop` launcher).

On a machine with several cards, pick one with `export TT_VISIBLE_DEVICES=<id>` (`tt-smi -ls`).

Everything then runs on this machine (`local` in step 1). To start the measurements from another computer over ssh
instead, copy `ttem/ttem.conf.example.json` to `ttem/ttem.conf.json` and enter your host there (`ttem/README.md`);
every variable in its `server_env` is exported on the host before a run (e.g. `TT_VISIBLE_DEVICES`, `TT_METAL_CACHE`, `PATH`).

## Step 1: platform parameters

```bash
bash 1_measure_params.sh n300 local      # writes the ten run folders under ttem/runs/n300/ and runs them one after another
bash 1_measure_params.sh p100a local
```

The ten runs per board: `all_n16` (every operation of Fig. 5 and the stage times, 16 cores), `add_n56` (ε_sync),
`pod`, `pod2c` (cold board), `pod2h` (heated board), `dmcal`, `dmcal_rand`, `noc2`, `gapc2c`, `gapmc`. The generated
`plan.csv` / `run.conf` are byte-identical to those of our runs. Protocol (`ttem/server/ttem_run.sh`): reset
(`tt-smi -r`) and 10 s idle; one untimed JIT run per point; a probe sets the iterations for a 30 s interval; per pass a
reset, 10 s, one heavy-matmul warm-up and every point once through TT-Ember `auto.py` (telemetry every 20 ms); 5 s
trimmed at both ends of each interval. The finished runs end up in `ttem/runs/<board>/<time>_<campaign>/`.

## Step 2: validation measurements

```bash
nohup bash 2_measure_validation.sh n300 3 > /dev/null 2>&1 &     # 3 passes, as in the paper
nohup bash 2_measure_validation.sh p100a 3 > /dev/null 2>&1 &
```

Kernels and TT-NN operations not used for any parameter: floor (constant power of this card today), set A (binary
kernels ex2/ex3/prim, 5 kernels × 14 core counts), set B (26 TT-NN operations on the full grid), set N (TT-NN FPU and
matmul operations, 256 and 128 tiles per core), floor again. Output in `$WORK/r30val/`; at the end the chain writes the
small CSVs that step 3 reads: `<plan>_<board>_sazetak.csv` (interval summaries) and `floor{,_end}_<board>_trim.csv`.
If you measure on another machine, copy these CSVs into `data/r30val/` or set `VAL=`.

## Step 3: analysis and comparison

```bash
bash 3_analyze.sh                        # RUNS=ttem/runs, VAL=data/r30val, output in out/
RUNS=/path/runs VAL=/path/r30val bash 3_analyze.sh params figures validation compare
```

| stage | what it does | main outputs (under `out/validacija/`) |
|---|---|---|
| params | floor fit a(n), β; DRAM, core-to-core, multicast times and energies; `ttem extract` of the 16- and 56-core runs; tables; stationarity of the windows | `r30_<b>/pod_final_<b>.csv`, `dmcal_tabela_<b>.csv`, `gap_tabela_<b>.csv`, `noc2_tabela_<b>.csv`, `eps_dram_po_n*.csv`, `r30_obe/{lad,valops,gelu2}_tabela_<b>.csv`, `r30_<b>/stacionarnost/` |
| figures | Figs. 3-5 | `r30_obe/fig/k_floor_whbh_compact.pdf`, `k_dm_whbh.pdf`, `k_ops_whbh_cyc.pdf` |
| validation | predictor tables, predictions of sets A, B, N from your parameters, comparison with your measurements; the paper's blind prediction (paper parameters) against your measurements, Fig. 6 | `r30_valid/predikcija_*`, `poredi_r30val_final_<b>.csv`, `poredi_slepa_<b>.csv`, `k_validacija_kompakt.pdf` |
| compare | every table of `reference/` against yours (identical, or median / largest relative difference), and your validation counted as in the paper | printed |

Both boards are needed: the figures, the DRAM energy fit and the validation scripts use n300 and p100a together. For
each campaign the newest `<time>_<campaign>` folder in `RUNS/<board>/` is used.

Check: run on our measurements, step 3 reproduces every table in `reference/` byte for byte and prints
`all: 213 / 215 within 10 %`, the number in the paper.

### Where each parameter comes from

`<b>` = n300 or p100a; scripts under `analysis/`, outputs under `out/validacija/`.

| paper item | script | output file | column / rule |
|---|---|---|---|
| a(n) at 45 °C, β (Sec. 5.1, Fig. 3) | `r30_<b>/pod_final.py` | `pod_final_<b>.csv`, `pod_final_beta_<b>.json` | kernel opf_base_k32: a45 = a60 − 15 β; `beta_W_per_C` |
| per-core slope 29-38 mW | `r30_<b>/pod_final.py` | `pod_final_<b>.csv` | slope of a60(n) |
| first-5-s underestimate (Sec. 4) | `r30_<b>/stacionarnost/stacionarnost.py` | `stac_tacke.csv` | median `P_head_pct_dyn`, points with P_dyn > 2 W |
| t_sync, t_unpack, t_pack (Table 4) | `ttem/ttem.py extract` | `r30_obe/params_n300_all_n16_beta_novi.csv`, `r30_p100a/params_all_n16_beta_novi.csv` | 16 cores |
| t_op, cycles (Sec. 5.2, Fig. 5a) | `r30_obe/tabele_iz_ttem_<b>.py` | `r30_obe/valops_tabela_<b>.csv` | `t_A16` × clock |
| ε_unpack, ε_pack, ε_op, ε_MAC (Table 5, Fig. 5b) | `r30_obe/tabele_iz_ttem_<b>.py` | `r30_obe/lad_tabela_<b>.csv`, `gelu2_tabela_<b>.csv` | n = 16 |
| ε_sync (Table 5) | `ttem/ttem.py extract` (add, 56 cores) | `params_*_add_n56_beta_novi.csv` | `eps_step` ≤ 0 → "--" |
| τ_r, τ_w, k_copy (Fig. 4a-e) | `r30_<b>/dmcal_analiza.py` | `dmcal_tabela_<b>.csv` | |
| ε_r, ε_w (Table 6) | n300: `r30_n300/dmcal_rand_analiza.py` + `eps_dram_po_n.py`; p100a: `r30_p100a/eps_dram_p100a_dmcal.py` | `r30_n300/eps_dram_po_n.csv` (n300 rows), `r30_p100a/eps_dram_po_n_dmcal_p100a.csv` | median over n = 9-56 |
| τ_c2c, τ_mc,data, t_sig (Fig. 4f-h) | `r30_<b>/gap_analiza.py` | `gap_tabela_<b>.csv` | 56 cores |
| ε_c2c, ε_mc (Table 6) | `r30_<b>/noc2_analiza.py` | `noc2_tabela_<b>.csv` | n = 56 |
| validation, sets A, B, N | `r30_valid/napravi_tabele_r30.py`, `provera_v2.py`, `provera_n.py`, `predikcija_k21.py`, `poredi_r30val_final.py` | `r30_valid/predikcija_provera_{v2,n}_<b>.csv`, `poredi_r30val_final_<b>.csv` | |
| blind prediction, Fig. 6 | `slepa_predikcija/slepa_A.py`, `slepa_BN.py`, `r30_valid/poredi_slepa.py`, `slika_validacija_kompakt.py` | `r30_valid/poredi_slepa_<b>.csv`, `k_validacija_kompakt.pdf` | |

The blind prediction uses only the model as written in the paper (`slepa_predikcija/paper_model.tex`) and the
published parameter values (`slepa_predikcija/params.py`); the procedure is in `POSTUPAK_A.md` and `POSTUPAK_BN.md`.

## Fixed inputs and constants

- `analysis/fixed_inputs/`: tables of earlier campaigns with 4.5 s intervals that the 30 s campaigns do not re-measure:
  `lad_tabela_<b>.csv`, `opcal_tabela_<b>.csv`, `gelu2_tabela_<b>.csv`, `sync_tabela_<b>.csv` and `ttovh_<b>_sazetak.csv`
  (TT-NN host call overhead t_call). `napravi_tabele_r30.py` takes from them only the copy kernel time (opf_copy),
  t_call, the sync table and the 56-core rows; everything else is replaced by your step-1 results. They affect only the
  time predictions of TT-NN operations (sets B, N), not any parameter in the paper.
- Hand-entered constants: k_copy for 2:1 read:write traffic (an earlier dmcal measurement, in
  `r30_obe/slika_dm_whbh_kompakt.py`, `r30_valid/predikcija_k21.py`, `provera_v3.py`, `slepa_predikcija/params.py`);
  `EPS_P` in `r30_valid/predict_val_paper_tsync.py` (rounded Table 6 values); floor constants in
  `r30_<b>/stacionarnost/stacionarnost.py` (used only to express the first-5-s error as a share of the dynamic power);
  `r30_<b>/floorT_model.json` (an earlier floor fit, used only for power columns the paper does not use); the set B
  p100a matmul program configuration and the TT-NN core counts (64 n300, 110 p100a); the set B broadcast correction and
  the set N matmul unpack factor in `r30_valid/poredi_r30val_final.py` (documented there).
- `ttem extract` takes its comparison column (`paper`, `paper_table`) from the r30 tables in `reference/`;
  `3_analyze.sh` passes your floor fit with `--beta-json`.

## Folder names

The original work used Serbian names, kept so the scripts run unchanged: validacija = validation, r30 = 30 s
intervals, obe = both boards, r30_valid = model validation, slepa_predikcija = blind prediction, pod = floor (constant
power), tabela = table, sazetak = summary, poredi = compare, provera = check, predikcija = prediction, slika = figure,
stacionarnost = stationarity. Some comments in the scripts are in Serbian.

## Known limitations

- Constant power and telemetry filtering depend on the firmware (here 19.12.0) and differ from card to card; the
  validation therefore uses the floor of the validation card measured on the same day.
- The n300 TDC telemetry is low-pass filtered (time constant about 0.75 s); intervals of a few seconds underestimate the
  dynamic power, hence the 30 s intervals with 5 s trim.
- A different TT-Metal can change kernel timings, particularly of TT-NN operations.
- Kernel inputs: compute kernels N(0,1) from `std::mt19937` seed 42 (`|N(0,1)|` for log and sqrt; uniform for the
  unpack and pack timing kernels); data-movement kernels uniform random values.

## Citation and license

Please cite the paper (`CITATION.cff`). License: Apache License 2.0 (`LICENSE`).
