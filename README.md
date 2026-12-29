# Component-level energy analysis of Tenstorrent accelerators: our measurements and results

Branch `results` of the replication package of *Component-Level Energy Analysis of Spatial AI Accelerators: A
Tenstorrent Case Study* (Wormhole n300, Blackhole p100a). Branch `main` holds the measurement programs, plans and
analysis scripts that recreate everything; this branch holds what we measured with them and what the analysis gives.
The branch shares no history with `main`. To get only this branch:

```bash
git clone --branch results --single-branch https://github.com/filipradojevic/TT-Energy.git tt-energy-results
```

```
results/parameters/<board>_<campaign>/   platform parameters as extracted by ttem from our runs (all_n16: 16 cores, add_n56: ε_sync at 56 cores)
    params_table.md / .csv                 every parameter with unit, core count, our value and the paper value
    params.csv, points.csv, params.pdf     per-parameter fits, per-point time/energy/power/temperature, fit plots
results/figures/                         figures of the paper, PDF (as in the paper) and PNG:
    fig3_constant_power_vs_cores_and_temperature     constant power a(n) at 45 °C and its temperature slope β
    fig4_data_movement_times_dram_noc_multicast      DRAM read/write time per tile on NoC0/NoC1, k_copy, core-to-core and multicast times
    fig5_operation_cycles_and_energy_per_element     cycles per tile and energy per element of every FPU, SFPU and matmul operation
    fig6_model_validation_prediction_error           prediction error of the model on the validation kernels (binary kernels and TT-NN)
    extra/dram_read_write_bandwidth_vs_cores_{timing,energy}_campaign_<board>.png
                                                     DRAM bandwidth vs. core count per requests in flight and NoC (not in the
                                                     paper; axis labels in Serbian: čitanje = read, upis = write, broj jezgara = cores)
results/analysis_output/                 complete output of step 3 (3_analyze.sh) on these measurements: every table, fit and
                                         validation comparison behind the paper (folder layout as in main's analysis/)
measurements/runs/<board>/<run>/         raw step-1 runs (30 s intervals, 5 s trim), n300 20261207_*, p100a 20261208_2141_*
    plan.csv, run.conf                     the plan as written by ttem (main's 1_measure_params.sh regenerates them byte for byte)
    rep_<k>/<kernel>/<grid>/regular/       telemetry.txt (UMD telemetry, 50 Hz), program_intervals.csv, summary.txt, launcher.log
measurements/r30val/                     step-2 validation measurements: interval summaries <plan>_<board>_sazetak.csv,
                                         trimmed floor files floor{,_end}_<board>_trim.csv, chain logs
MANIFEST.sha256                          SHA-256 of every file (check: shasum -a 256 -c MANIFEST.sha256)
```

## Where the numbers of the paper are

`<b>` = n300 or p100a; paths under `results/analysis_output/`.

| paper item | file |
|---|---|
| constant power a(n) at 45 °C, β (Sec. 5.1, Fig. 3) | `r30_<b>/pod_final_<b>.csv`, `r30_<b>/pod_final_beta_<b>.json` |
| first-5-s underestimate (Sec. 4) | `r30_<b>/stacionarnost/stac_tacke.csv` |
| t_sync, t_unpack, t_pack (Table 4) | `r30_obe/params_n300_all_n16_beta_novi.csv`, `r30_p100a/params_all_n16_beta_novi.csv` (also `results/parameters/`) |
| t_op, cycles (Sec. 5.2, Fig. 5a) | `r30_obe/valops_tabela_<b>.csv` |
| ε_unpack, ε_pack, ε_op, ε_MAC (Table 5, Fig. 5b) | `r30_obe/lad_tabela_<b>.csv`, `r30_obe/gelu2_tabela_<b>.csv` |
| ε_sync (Table 5) | `r30_obe/params_n300_add_n56_beta_novi.csv`, `r30_p100a/params_add_n56_beta_novi.csv` |
| τ_r, τ_w, k_copy (Fig. 4a-e) | `r30_<b>/dmcal_tabela_<b>.csv` |
| ε_r, ε_w (Table 6) | `r30_n300/eps_dram_po_n.csv` (n300 rows), `r30_p100a/eps_dram_po_n_dmcal_p100a.csv` |
| τ_c2c, τ_mc,data, t_sig (Fig. 4f-h) | `r30_<b>/gap_tabela_<b>.csv` |
| ε_c2c, ε_mc (Table 6) | `r30_<b>/noc2_tabela_<b>.csv` |
| validation, sets A, B, N (Sec. 5.4) | `r30_valid/predikcija_provera_{v2,n}_<b>.csv`, `r30_valid/poredi_r30val_final_<b>.csv` |
| blind prediction, Fig. 6 (213 / 215 within 10 %) | `r30_valid/poredi_slepa_<b>.csv`, `slepa_predikcija/slepa_{A,BN}.csv` |

The figures are written by step 3 as `r30_obe/fig/k_floor_whbh_compact`, `k_dm_whbh`, `k_ops_whbh_cyc` and
`r30_valid/k_validacija_kompakt` (Figs. 3-6); `results/figures/` holds the same files under descriptive names.

The scripts that write each file are listed in `main`'s README ("Where each parameter comes from").

## Recreating the results from these measurements

With both branches side by side (no card needed, about 1.5 min):

```bash
git clone https://github.com/filipradojevic/TT-Energy.git tt-energy                      # branch main
cd tt-energy
RUNS=../tt-energy-results/measurements/runs VAL=../tt-energy-results/measurements/r30val bash 3_analyze.sh
```

Check (16 Dec 2026): this gives every table of `main`'s `reference/` identical (39 / 39) and prints
`all: 213 / 215 within 10 %`; the files in `results/` are its output. The figure PDFs it writes differ from
`results/figures/` (paper names above) only in the creation date, and the logs in `r30_valid/` only in their time stamps.

## Notes

- Host names, user names and home paths in the logs and manifests were replaced by placeholders (`n300-param-host`,
  `p100a-param-host`, `n300-valid-host`, `p100a-valid-host`, `$WORK`, `$HOME`); no measured value was changed.
- The `results/` folders that ttem writes inside each run were removed (`ttem extract` regenerates them).
- The tables of the earlier 4.5 s campaigns that the validation still reads are in `main` under
  `analysis/fixed_inputs/` (identical to ours) and are not repeated here.
- Measured with firmware bundle 19.12.0 and KMD 2.9.0 on both boards; tt-metal as in `main`'s README.

## Citation and license

Please cite the paper (`CITATION.cff` on branch `main`). License: Apache License 2.0 (`LICENSE`).
