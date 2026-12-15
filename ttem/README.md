# ttem: one measurement = one folder

`ttem.py` measures the compute parameters of one operation (ε_step, ε_unpack, ε_pack, ε_op, t_unpack, t_pack, t_sync, t_op)
on one board. It writes a plan, starts it on the accelerator host, downloads the results and extracts the parameters with
the formulas of the paper, then compares them with the paper (its r30 tables in `../reference/`).

The constant-power, DRAM and NoC campaigns are run with `ttem.py campaign <plan>` (plans in `../plans/`, see
`../1_measure_params.sh`) and extracted by the scripts in `../analysis/` (`../3_analyze.sh`).

## Setup

```bash
cp ttem.conf.example.json ttem.conf.json     # edit: ssh hosts, remote_dir, server_env (paths on the host)
```

`--host local` runs everything on the machine with the card (no ssh). Other hosts are reached with `ssh` (keys only);
`jump` is an optional jump host.

## Commands

```bash
python3 ttem.py plan    --board n300 --op add --cores 16,56      # write the plan only, to look at it
python3 ttem.py measure --board n300 --op add --cores 16,56 --host my-n300
python3 ttem.py status  <run>
python3 ttem.py fetch   <run>                                     # download, then extract -> results/params.pdf
python3 ttem.py stop    <run>
python3 ttem.py extract --board n300 --op add --data <run> --beta-json <pod_final_beta_n300.json>   # as 3_analyze.sh calls it
```

`--op` takes one or more operations (`add,mul`), or `sfpu`, `fpu`, `all`. `--cores` takes a list or a range (`16-56`:
every rectangular grid in between).

## Protocol (server/ttem_run.sh, same as the paper)

1. Wait until no other ttem run or measurement program uses the card.
2. Reset (`tt-smi -r`), 10 s; one JIT run per kernel variant; one probe per point, which sets the iterations for an
   interval of about 4.5 s.
3. For each repetition (default 3): reset, 10 s, one heavy-matmul warm-up, then every point once through TT-Ember
   `auto.py` (UMD telemetry polled every 20 ms) and `parser.py`. A failed point is retried once after a reset;
   a point whose `summary.txt` lacks the expected parameters is marked `mismatch`.

A run folder holds `manifest.json`, `plan.csv`, `run.conf`, `log.txt`, `iters.csv`, `status.csv` and
`rep_<k>/<point>/<grid>/regular/` (TT-Ember output: `program_intervals.csv`, `telemetry.txt`, `summary.txt`).
A stopped run can be started again; points with output are skipped.

## Extraction

Energy of a point: E − [P_base + β (T_chip − T_chip,base)]·T, with P_base from the floor point of the same repetition
and core count and β from the paper's floor fit (`../reference/r30_<board>/pod_final_beta_<board>.json`).

| parameter | points | rule |
|---|---|---|
| ε_step | lad s0 | per tile |
| ε_unpack | lad c − s0 | per element |
| ε_pack | lad cp − c | per element |
| ε_op (SFPU) | lad op − cp | per element |
| ε_op (FPU) | (lad op − s0) − ε_pack | per element |
| ε_MAC | matmul K32 − K8 | per MAC |
| t_op | opf: [T(op) − T(ref)] / (128 tiles · K) | ref = base (FPU) or copy (SFPU) |
| t_unpack, t_pack | opcal: [T(unpack K=32) − T(base)] / 32, T(pack) − T(base) | per tile |
| t_sync | t(cp) − max(t_unpack, t_pack) | per tile |

Points where VCORE drops more than 15 mV below idle or AICLK is below nominal are flagged (changed operating point).
