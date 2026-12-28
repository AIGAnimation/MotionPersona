# Experiment logs

This folder holds the evaluation tables and training records behind the numbers in the MotionPersona paper.
`paper_numbers.csv` lists each paper number we have traced, the file and column it comes from, and its logged value.

## Contents

| Path | What it is |
|---|---|
| `paper_numbers.csv` | One row per paper number: table, row, column, the printed value, the logged value, and where it is logged. |
| `results/` | Evaluation tables written by `scripts/eval_tables.py`, one row per method and test set. |
| `results/sweep_slopes/` | Body-sweep slopes per metre of hip width, one file per run. |
| `training/prior/` | The stage-2 prior: config, the full training log, TensorBoard events and the end-of-run summary. |
| `training/codec/` | The stage-1 codec: config and the end-of-run summary. |

## Reading `paper_numbers.csv`

- `log_file`, `log_method`, `log_test_set` and `log_column` select one cell in `results/`.
- `transform` is the conversion from the logged value to the printed one. `x100` turns a fraction into a percentage. Lean ratios divide a slope by the data's forward-lean slope (149.78 degrees per metre).
- `rounding` is `direct` when the logged value rounds to the printed one. Seven numbers were printed after rounding twice, to three decimals and then to two, and are marked `two-step`. Each of them differs from direct rounding by 0.01.

## Runs

| Name in the tables | Paper row | Run |
|---|---|---|
| `ours` | Ours, the released model | prior `latfm_v6_v6` on codec `vae_v6_v6` |
| `CAMDM` | CAMDM baseline | `camdm_full_v5` |
| `data_x` | MotionPersona-X (data) | held-out reference takes retargeted to the other performers' bodies |
| `B2_rawddpm` | DDPM pose, 4 steps | `raw_full_v5_8x384` |
| `fm_full_v5_8x384` | FM pose, 2 steps | `fm_full_v5_8x384` |
| `C1`, `C2` | Codec ablations: no shape in the decoder, no boundary frames | `latfm_v6_c1`, `latfm_v6_c2` |
| `P*`, `S*` | Prior ablations | `latfm_v6_v6_<variant>` |
| `T3_grid`, `T4_copies` | Captured grid, geometric copies | `latfm_grid_v5_idattr`, `latfm_copies_v5_idattr` |

The `provenance` column of each results table names the rollout directory it was computed from.
Test sets: `own` is the own-body set, `seen`, `withheld` and `heldout` are the three cross-body sets.

## Checkpoints

`training/*/DONE.json` records the SHA-256 of every checkpoint a run wrote.
The `best.ckpt` hashes there are the checkpoints the tables evaluate.
The released `prior.ckpt` and `codec.ckpt` are converted from them: EMA weights are merged into the prior and both are stored in fp32, so their hashes differ.

The prior trained for 100 epochs on 4 ranks in 1102 minutes, as the last line of `training/prior/log.txt` records.
The codec's step-by-step training log was not kept; only its config and end-of-run summary remain.

## Reproducing a table

The released code regenerates the results tables from rollouts:

```bash
python scripts/eval_rollout.py --help
python -m evaluation.run_metrics rollouts --help
python scripts/eval_tables.py --runs ours=save/eval/released --ref save/eval/reference -o save/eval/tab_main.csv
```
