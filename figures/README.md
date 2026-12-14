# Figures and tables

Generated from `results/` by `python src/aggregate.py --results results --out figures`
(21 Nov 2026, after the coreBCE runs). Rerun that command after any new results;
it needs no GPU. All numbers are mean ± sample std over the 10 official test folds.

| File | What it shows |
| --- | --- |
| `macro_f1_overview.png` | Test macro-F1 of every model, mean ± 1 SD (`python scripts/plot_overview.py`) |
| `main_table.md`, `main_table.csv` | Main table: every condition, accuracy and macro-F1, plus SVM and PANNs |
| `per_fold.csv` | Test accuracy and macro-F1 of every run (condition × fold) |
| `paired_folds.png`, `paired_diffs.csv` | Per-fold macro-F1 of each condition against `core`, one line per fold; solid = better than core |
| `per_class_delta.png`, `per_class_f1.csv` | Change in per-class F1 against `core` |
| `confusion_diff.png`, `confusion_top_pairs.txt` | How the confusion matrix changes against `core`, and the three largest changes per condition |
| `val_curves.png` | Validation macro-F1 per epoch, mean ± std over folds |
| `pilot_curve.png` | Pilot run (11 Nov) used to fix 100 epochs |

The salience table (foreground vs background clips) is in `results/salience_summary.csv`
and in `FULL_PIPELINE_RU.md`, section 12.

Note: the figures above compare every condition with `core`. The mix conditions also
change the loss (BCE), so compare them with the loss control `coreBCE` when you present
them: the table in `FULL_PIPELINE_RU.md`, section 12 ("Контроль лосса"), does this.

## External validation (`figures/external/`)

Generated from `results/external/` by `python src/external_report.py` (22 Nov 2026). It reads only the saved fold JSONs, so it needs no audio, cache or GPU.
Every condition is compared with `coreBCE`, the loss-matched control of the mixes.

| File | What it shows |
| --- | --- |
| `external_table.md`, `external_table.csv` | One row per condition: US8K and external scores, and the external gain over `coreBCE` measured five ways (macro-F1, balanced accuracy, without car_horn, verified labels only, ensemble), plus clips fixed / broken |
| `paired_us8k_vs_external.png` | Per-fold macro-F1 difference vs `coreBCE`: US8K on the left, external set on the right |
| `per_class_delta_external.png` | Per-class F1 change vs `coreBCE` on the external set, with class sizes |
| `car_horn_precision_recall.png` | car_horn precision and recall per condition: mix models predict it about 40% more often |
| `clip_flips.png` | Clips each condition fixes and breaks vs `coreBCE` (majority vote of 10 fold models) |
| `hard_clips.png`, `hard_clips.txt` | The 174 clips that all 90 models get wrong, by class, and their paths for a listening check |

Headline: on US8K every mix is below `coreBCE`; on the external set `mix2` (+1.9 pp,
8/10 folds) and `pitch` (+1.1 pp, 8/10) are above it, and theirs are the only gains
that stay positive under all five measures. The gains of `mix2Aug` and `mix3` come
almost entirely from car_horn. Effects are about one model-to-model SD (≈1.5 pp),
with one seed per fold.
