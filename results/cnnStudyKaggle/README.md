# CNN architecture and training study: final results

All nine configurations completed ten folds and 100 epochs per fold under
condition A (original audio only). All 90 held-out evaluations finished on
18 November 2026 at 13:59:51 Asia/Qyzylorda. None of the eight changes produced
a consistent improvement over the baseline. The larger models' additional cost
is not supported by a consistent gain in this experiment.

**The validation-selected configuration remains `widthDouble`.** Its mean best
validation macro-F1 was 79.30%, versus 78.68% for baseline. This choice was frozen
before any test evaluation. Baseline has the highest observed mean test macro-F1
in the preregistered grid; this retrospective comparison does not replace the
validation selection or justify tuning further settings on these test results.

## Comparison

Values are unweighted mean ± sample standard deviation across ten test folds.
Time is measured per complete 100-epoch run on the same Tesla T4/PyTorch environment.
The shared baseline appears once; every variant changes only the named setting.

| Configuration | Blocks / channels | Dropout | Adam LR | Parameters | Test macro-F1 (%) | Test accuracy (%) | Minutes/run |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | 4 / [16, 32, 64, 128] | 0 | 0.001 | 98,922 | 75.46 ± 4.61 | 74.15 ± 5.51 | 7.24 ± 0.18 |
| Depth 3 | 3 / [16, 32, 64] | 0 | 0.001 | 24,170 | 73.17 ± 3.57 | 72.51 ± 3.83 | 6.43 ± 0.17 |
| Depth 5 | 5 / [16, 32, 64, 128, 256] | 0 | 0.001 | 395,882 | 75.12 ± 3.93 | 73.76 ± 4.53 | 7.79 ± 0.19 |
| Half width | 4 / [8, 16, 32, 64] | 0 | 0.001 | 25,274 | 73.21 ± 5.59 | 71.87 ± 5.61 | 6.30 ± 0.17 |
| Double width | 4 / [32, 64, 128, 256] | 0 | 0.001 | 391,370 | 75.15 ± 5.73 | 74.22 ± 6.18 | 12.80 ± 0.25 |
| Dropout 0.2 | 4 / [16, 32, 64, 128] | 0.2 | 0.001 | 98,922 | 74.72 ± 5.06 | 73.49 ± 5.12 | 7.26 ± 0.17 |
| Dropout 0.5 | 4 / [16, 32, 64, 128] | 0.5 | 0.001 | 98,922 | 74.99 ± 5.05 | 73.83 ± 5.78 | 7.27 ± 0.18 |
| LR 0.0001 | 4 / [16, 32, 64, 128] | 0 | 0.0001 | 98,922 | 74.54 ± 3.98 | 73.21 ± 4.20 | 7.25 ± 0.18 |
| LR 0.01 | 4 / [16, 32, 64, 128] | 0 | 0.01 | 98,922 | 73.43 ± 6.61 | 72.57 ± 6.96 | 7.25 ± 0.19 |

All 90 runs total **11.60 hours of measured training and diagnostic evaluation**.
This includes optimizer steps and full training/validation passes every epoch;
it excludes loading, checkpoint writes, report generation, interruptions and
test evaluation. The two Kaggle sessions took about 12 hours 21 minutes combined,
excluding the gap between sessions. The notebook exposed two T4 devices, but the
runner consistently used one. Historical RTX 5080, laptop CPU and interrupted
Colab results are separate and are not included in these means or times.

## Fold consistency and the cost of each change

The descriptive rule, fixed before test evaluation, requires positive mean
macro-F1 change and improvement in at least eight of ten matched folds. No
variant meets it. The values below are differences from unrounded fold scores.

| Change | Mean macro-F1 change (pp) | Folds with higher macro-F1 | Parameters relative to baseline | Training time relative to baseline |
|---|---:|---:|---:|---:|
| Depth 3 | −2.28 | 2/10 | 0.24× | 0.89× |
| Depth 5 | −0.33 | 5/10 | 4.00× | 1.08× |
| Half width | −2.25 | 3/10 | 0.26× | 0.87× |
| Double width | −0.31 | 4/10 | 3.96× | 1.77× |
| Dropout 0.2 | −0.74 | 3/10 | 1.00× | 1.00× |
| Dropout 0.5 | −0.47 | 2/10 | 1.00× | 1.00× |
| LR 0.0001 | −0.92 | 3/10 | 1.00× | 1.00× |
| LR 0.01 | −2.02 | 4/10 | 1.00× | 1.00× |

Increasing depth to five blocks quadruples the parameter count and increases
training time by about 8%, without a consistent test benefit. Doubling width
costs about 77% more training time and nearly four times the parameters. Its
accuracy advantage is only 0.07 percentage points on average (six folds improve),
while macro-F1 is 0.31 points lower. These measurements do not justify either
increase as a reliable accuracy improvement.

Depth 3 and half width reduce parameters by approximately 76% and 74%, and
training time by 11% and 13%. They may suit a strict model-size constraint, but
their roughly 2.3-point macro-F1 reductions are a quality tradeoff. They are not
improvements on the study's performance objective.

Neither dropout setting improves test macro-F1 consistently. Lowering the
learning rate to 0.0001 also fails to improve it. Raising it to 0.01 gives the
lowest stability across test folds (macro-F1 SD 6.61 points) and a lower mean.
The fixed budget makes these training-time comparisons comparable; it does not
measure how quickly each model would reach a chosen target quality.

![Matched fold differences](report/paired_fold_changes.png)

![Model size and training cost](report/size_time_tradeoff.png)

## What the epoch curves show

It is useful to inspect **both loss and accuracy for every epoch**, alongside
macro-F1. Accuracy alone hides changes in confidence and class balance. A rising
validation loss while training loss falls exposes overfitting even if validation
accuracy or macro-F1 still improves. For this reason, checkpoints use validation
macro-F1 rather than the final epoch or the minimum training loss.

![Training and validation curves](report/training_validation_curves.png)

Dashed lines are training metrics and solid lines are validation metrics, both
computed in evaluation mode on original audio. Shading shows ±1 sample SD across
folds, not a confidence interval. Individual fold curves are available in
`report/curves_<configuration>.png`; the [PDF](report/training_validation_curves.pdf)
preserves the combined figure at publication resolution.

- **Baseline overfits while its classification metrics keep improving.** Mean
  training macro-F1 grows from 88.19% at epoch 10 to 98.66% at epoch 100;
  validation macro-F1 grows from 66.29% to 73.95%, while validation loss rises
  from 1.27 to 1.78. The mean training–validation F1 gap at the selected checkpoint
  is 20.68 percentage points. Nine folds have higher final validation loss than
  at their best-F1 checkpoint.
- **Additional depth fits training data faster.** Depth 5 already reaches mean
  training macro-F1 of 96.18% at epoch 10 and selects its best checkpoint around
  epoch 50 on average, versus epoch 70 for baseline. Its checkpoint F1 gap is
  larger (21.65 points), and the faster fit does not deliver a consistent test gain.
  Depth 3 learns more slowly and has a smaller gap (16.79 points), together with
  lower held-out performance.
- **More width does not remove overfitting.** Double width's checkpoint gap is
  20.51 points, close to baseline; both approach near-perfect training F1 late
  in training. Its higher validation selection score does not transfer to a
  consistent improvement on the corresponding test folds.
- **Dropout after pooling has limited benefit here.** Dropout 0.5 reduces the
  checkpoint F1 gap to 18.39 points, but final validation loss still exceeds its
  best-F1-checkpoint value in all ten folds. Lower training scores or a smaller
  gap alone do not establish better generalization.
- **Learning rate changes convergence and confidence.** At epoch 10, training
  F1 is 80.25% for LR 0.0001, versus 88.19% for baseline. Its final validation
  loss is lower (1.15 versus 1.78), without better test F1. LR 0.01 shows large
  fluctuations and higher final validation loss (2.09), despite fitting the
  training data almost perfectly. Loss and F1 therefore need to be read together.

## Protocol, evidence and limits

Preprocessing remains mono 22,050 Hz audio, four-second center crop/pad, and
64×173 log-mel inputs. Each convolution block is Conv/BatchNorm/ReLU/MaxPool;
depth variants remove or add the final block. Global average pooling precedes
dropout and the classifier. Adam, batch size 64, seed `1000 + test_fold`, the
100-epoch budget, normalization fitted on training originals, and official fold
assignments are shared across configurations. Fold `k` is test, `k % 10 + 1` is
validation, and the other eight folds are training. Earliest best validation F1
breaks checkpoint ties.

[selection.json](selection.json) froze the validation ranking at 08:59:32 UTC,
after all training and before test evaluation. Every test artifact references
the selection hash and checkpoint hash. The [artifact audit](artifact-audit.json)
verified 90 complete histories, 9,000 epochs, all 90 checkpoint hashes, all
validation hashes, test metrics independently recomputed from 90 confusion
matrices, sample SDs, and all 80 matched fold comparisons. The checkpoint hash
checks used the full local archive; checkpoints are deliberately excluded from Git.

The [full generated report](report/REPORT.md), [comparison CSV](report/comparison.csv),
[per-fold results](report/per_fold.csv), [epoch metrics](report/epoch_metrics.csv),
raw [validation histories](validation) and [test records](test) make the findings
reviewable without access to the private Kaggle notebook. [Provenance](provenance.json)
records its version and the downloaded archive checksum. Recheck the included
artifacts from the repository root with:

```sh
python scripts/verify_study_artifacts.py results/cnnStudyKaggle
```

The full archive and checkpoints are retained locally under `.downloads/` and
`experiments/cnnStudyKaggle/`. Add `--with-checkpoints` when verifying that full
output. Report scripts use the included measurements and do not retrain models.

These are descriptive results from ten folds and one matched seed per fold.
Training sets overlap, and this rotating-validation protocol is not nested
cross-validation. The validation-selected winner has no independent nested
estimate of model-selection performance. No statistical significance or universal
superiority is claimed. Five recording IDs occur under different classes across
the original predefined folds; those assignments were preserved and are recorded
in [the protocol](../../EXPERIMENTS.md). There was no post-test tuning.
