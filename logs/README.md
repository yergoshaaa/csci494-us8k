# Training and evaluation logs

Raw console output, kept as evidence of how the runs went. Per-epoch loss and validation
macro-F1 are also stored in every `results/<condition>/fold{k}.json` (`train_loss_curve`,
`val_curve`); these logs add the time per epoch and the setup lines.

| File | Date | What |
| --- | --- | --- |
| `pilot.txt` | 11 Nov | Pilot run (condition A = core, fold 1) that fixed 100 epochs |
| `main_runs.txt` | 11 Nov | 30 runs, conditions A/B/C (now core/pitch/stretch) |
| `runs_1121.txt` | 21 Nov | 60 runs: core (repeat), pitchStretch, mix2, mix2Aug, mix3, mix2Gaussian |
| `coreBCE.txt` | 21 Nov | 10 runs of the coreBCE loss control |
| `panns_embed.txt`, `panns_probe.txt` | 21 Nov | PANNs CNN14 embeddings and the logistic-regression probe |
| `downloads.txt` | 21 Nov | Download of the CNN14 weights and UrbanSound8K (MD5 check) |
| `aggregate_final.txt` | 21 Nov | Output of `src/aggregate.py` that produced `figures/` |

`runs_1121.txt` shows the paths of that day (`runs_1121/results/...`). Those files now live in
`results/<condition>/`; the repeat of core is in `results/reproducibility/core_rerun_1121/`.
The first lines of `runs_1121.txt` show one restart (output buffering); no run was lost.
