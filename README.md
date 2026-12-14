# Does Audio Augmentation Help a Small CNN on UrbanSound8K?

A controlled study of pitch shift, time stretch and sound mixing, with pretrained
references. Final project for CSCI 494 Deep Learning (Nazarbayev University, fall 2026).

**TL;DR.** No augmentation consistently improves a small CNN on UrbanSound8K
when the number of training updates is fixed. Switching the loss from
cross-entropy to BCE helps more than any augmentation (+1.8 pp macro-F1). Mixing
sounds costs about 2 pp on clean clips but helps on background clips (+3.0 pp)
and on new recordings from other collections (+1.9 pp). Pretraining matters far
more: a fine-tuned AudioSet AST reaches **85.9% macro-F1**, against 73.8% for the
CNN baseline.

![Test macro-F1 of every model](figures/macro_f1_overview.png)

## Question

Published results on augmentation for UrbanSound8K disagree: Salamon and Bello
(2017) report a CNN accuracy gain from 0.73 to 0.79, while Piczak (2015) found
simple augmentation of little use. We ask whether augmentation helps a small CNN,
and for which classes and conditions.

Hypothesis: real city sounds overlap, so mixing clips of different classes
should help more than pitch shift or time stretch, especially on background
sounds.

## Method

**Data and protocol.** UrbanSound8K: 8,732 clips of up to 4 s, 10 classes,
10 official folds (all clips of one recording stay in one fold). For run *k* the
test fold is *k*, the validation fold is *k*+1 and the other eight folds are for
training. The best epoch is chosen on validation; the test fold is scored once.
We report the mean and sample SD over the ten runs.

**Front end.** Mono audio at 22,050 Hz, centre-cropped or zero-padded to 4 s,
64-band log-mel spectrogram (FFT 1,024, hop 512) of size 64 × 173, each band
normalised with the training folds' statistics.

**Small CNN.** Four blocks (3 × 3 conv, batch norm, ReLU, 2 × 2 max pool) with
16/32/64/128 channels, global average pooling and a linear layer: 98,922
parameters. Adam, learning rate 10⁻³, batch 64, 100 epochs, seed 1000+*k*. The
settings were frozen before the main runs and never retuned.

**Conditions.** In every epoch each training clip is *replaced* by an augmented
version with probability 0.5, so all conditions get the same number of updates.

| Condition | Training inputs |
| --- | --- |
| `core` | original clips only (baseline, cross-entropy) |
| `pitch` | pitch shift by −2, −1, +1, +2 semitones |
| `stretch` | time stretch by ×0.81, 0.93, 1.07, 1.23 |
| `pitchStretch` | pitch or stretch, chosen with equal probability |
| `mix2` | mixture of two sources of different classes, levels within ±6 dB |
| `mix2Aug` | same pairs and levels as `mix2`, with pitch-shifted or time-stretched sources |
| `mix2Gaussian` | same mixtures plus white noise at 10–20 dB SNR |
| `mix3` | mixture of three sources |
| `coreBCE` | original clips only, BCE loss: the **loss control** for the mixtures |

A mixture keeps every source's label as a multi-hot target, which needs a BCE
loss. Moving from `core` to a mix therefore changes both the data and the loss.
`coreBCE` separates the two: mixes are compared with `coreBCE` (only the data
differs), and `coreBCE` with `core` (only the loss differs). Details:
[MIXES.md](MIXES.md).

**Reference models** on the same folds:
- MFCC + RBF-SVM (mean and SD of 20 MFCCs);
- frozen PANNs CNN14 embeddings + logistic regression;
- AST (`MIT/ast-finetuned-audioset-10-10-0.4593`, 85.6M parameters) fine-tuned for 5 epochs.

**Decision rule.** The primary metric is macro-F1. A condition counts as better
only if its mean improves **and** it wins on at least 8 of 10 folds. No
significance tests are reported, because the folds share most of their training
data.

## Results

### Test results on UrbanSound8K

Mean ± SD over the 10 folds, %. Mix conditions use BCE, so compare them with `coreBCE`.

| Model / condition | Accuracy | Macro-F1 |
| --- | --- | --- |
| `core` (original clips, baseline) | 72.4 ± 5.5 | 73.8 ± 5.9 |
| `pitch` | 73.6 ± 5.6 | 74.4 ± 5.3 |
| `stretch` | 72.6 ± 5.8 | 73.2 ± 5.8 |
| `pitchStretch` | 72.8 ± 7.1 | 74.7 ± 5.7 |
| `coreBCE` (loss control) | 74.2 ± 5.4 | 75.6 ± 4.1 |
| `mix2` | 72.8 ± 4.5 | 73.4 ± 4.3 |
| `mix2Aug` | 72.7 ± 5.4 | 73.7 ± 5.0 |
| `mix3` | 73.1 ± 5.4 | 73.9 ± 4.5 |
| `mix2Gaussian` | 70.3 ± 5.6 | 71.8 ± 5.3 |
| SVM (MFCC) | 63.0 ± 3.7 | 64.2 ± 3.7 |
| PANNs CNN14 + LR (frozen) | 82.1 ± 3.1 | 82.6 ± 3.4 |
| **AST, fine-tuned** | **84.9 ± 4.9** | **85.9 ± 4.4** |

All CNN conditions are within 2 pp of `core`, while the fold-to-fold SD is about
5 pp.

### Experiment 1: pitch shift and time stretch

Against `core`: `pitch` +0.7 pp, `stretch` −0.6 pp, `pitchStretch` +0.9 pp
macro-F1. Each wins on only 4 of 10 folds, so none passes the rule. In accuracy
(the metric of Salamon and Bello) our baseline matches theirs (72.4% vs 73%),
but our best gain is +1.2 pp, not +6 pp.

### Experiment 2: mixing and the loss control

Against `core` the mixes seem to change nothing (73.4–73.9%, `mix2Gaussian`
71.8%). The loss control splits this in two:

| Comparison | Δ macro-F1 | Folds better |
| --- | --- | --- |
| `coreBCE` − `core` (loss only) | +1.8 pp | 5/10 |
| `mix2` − `coreBCE` (data only) | −2.2 pp | 3/10 |
| `mix2Aug` − `coreBCE` | −1.8 pp | 5/10 |
| `mix3` − `coreBCE` | −1.6 pp | 3/10 |
| `mix2Gaussian` − `coreBCE` | −3.8 pp | 1/10 |

Without the control we would have concluded that mixing has no effect and
missed both effects.

![Per-fold macro-F1 against the baseline](figures/paired_folds.png)

### Foreground and background clips

Test accuracy (%) by salience, mean over 10 folds:

| Condition | Foreground | Background |
| --- | --- | --- |
| `core` | 78.2 | 61.2 |
| `coreBCE` | 81.2 | 61.0 |
| `pitch` | 80.6 | 60.6 |
| `mix2` | 78.7 | 61.3 |
| `mix2Aug` | 77.3 | **64.0** |

All models are much weaker on background clips. There `mix2Aug` beats `coreBCE`
by 3.0 pp on 7 of 10 folds, while losing 3.9 pp on foreground clips. Since
`coreBCE` equals `core` on background clips, the gain comes from the mixed data
rather than the loss. 7/10 is below the passing mark, so this is a trend.

### Experiment 3: new recordings

To test transfer, every one of the 90 trained CNNs was scored once on a second
test set: 2,011 four-second clips from WavCaps-Freesound, BBC Sound Effects, MAVD
and ESC-50, with recordings that also appear in UrbanSound8K removed. All models
lose about 22 pp of macro-F1 on this set. Against `coreBCE`, however, `mix2`
gains +1.9 pp and `pitch` +1.1 pp, each on 8 of 10 fold models.

Because the labels are noisy, a gain is accepted only if it stays positive under
five measures (pp over `coreBCE`):

| Condition | Macro-F1 | Balanced acc. | Without car horn | Verified labels | 10-model ensemble |
| --- | --- | --- | --- | --- | --- |
| `mix2` | +1.89 | +1.36 | +1.27 | +1.88 | +3.15 |
| `pitch` | +1.06 | +1.15 | +1.11 | +0.94 | +0.94 |
| `mix2Aug` | +0.81 | +1.38 | +0.15 | −0.15 | +1.67 |
| `mix3` | +0.69 | +0.04 | −0.08 | +1.22 | +1.90 |

Only `mix2` and `pitch` pass all five. Most of the apparent gain of `mix2Aug` and
`mix3` comes from car horn, which every mix model predicts about 40% more often.
Full report: [results/external/summary.md](results/external/summary.md).

![Macro-F1 difference from coreBCE: UrbanSound8K vs new recordings](figures/external/paired_us8k_vs_external.png)

### Pretrained models

AudioSet pretraining changes the result by an order of magnitude more than
augmentation. AST beats `core` on all ten folds (+12.1 pp on average, range +7.8
to +25.9), `coreBCE` on all ten (+10.3 pp) and PANNs on eight of ten (+3.3 pp).
It is the only model in the study that passes the 8-of-10 rule against the
strongest previous model. The full 10-fold AST run took 131.6 GPU-minutes on
Kaggle T4s.

Test macro-F1 (%) per fold:

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `core` | 77.5 | 77.2 | 68.7 | 71.4 | 80.2 | 76.2 | 64.9 | 64.7 | 80.0 | 77.2 |
| SVM | 63.2 | 62.1 | 61.7 | 62.2 | 68.9 | 61.6 | 65.6 | 59.2 | 67.1 | 71.0 |
| PANNs | 84.1 | 81.5 | 79.2 | 78.0 | 85.4 | 76.9 | 83.5 | 85.7 | 85.8 | 85.5 |
| AST | 87.3 | 85.0 | 77.6 | 83.9 | 91.6 | 86.9 | 90.8 | 80.6 | 89.0 | 86.2 |

Per-class test F1, mean over 10 folds:

| Class | `core` | `coreBCE` | PANNs | AST |
| --- | --- | --- | --- | --- |
| air conditioner | 0.447 | 0.498 | 0.666 | **0.723** |
| car horn | 0.898 | 0.866 | 0.801 | **0.928** |
| children playing | 0.759 | 0.770 | 0.907 | **0.913** |
| dog bark | 0.821 | 0.830 | 0.861 | **0.935** |
| drilling | 0.689 | 0.695 | 0.770 | **0.789** |
| engine idling | 0.638 | 0.712 | 0.755 | **0.798** |
| gun shot | 0.944 | 0.951 | 0.959 | **0.977** |
| jackhammer | 0.644 | 0.664 | 0.743 | **0.751** |
| siren | 0.789 | 0.779 | **0.913** | 0.896 |
| street music | 0.750 | 0.793 | **0.882** | 0.879 |

### Architecture check

Before the main study, nine CNN variants (3 or 5 blocks, half or double width,
dropout 0.2 or 0.5, learning rate 10⁻⁴ or 10⁻²) were trained on all ten folds of
original clips. None improved macro-F1 on eight or more folds, so the original
network was kept. The same network scored 75.5% on Kaggle and 73.8% on the lab
PC: a 1.7 pp machine effect, as large as the augmentation effects. All main CNN
runs were therefore done on one PC. Report:
[results/cnnStudyKaggle/](results/cnnStudyKaggle/README.md).

## Conclusions

- With a fixed number of training updates, no augmentation (pitch shift, time
  stretch or sound mixing) improves the small CNN consistently on UrbanSound8K.
- A loss change alone helps more than any augmentation. The loss control was
  needed to see that mixing costs accuracy on clean clips but helps on background
  clips and on new recordings, where sounds overlap.
- The fine-tuned AudioSet AST gives the best result, 85.9% macro-F1: better than
  the baseline on every fold and than frozen PANNs on eight of ten.

**Limitations.**
- One seed per fold, so 1–2 pp effects are comparable to run-to-run noise.
- The folds share training data, so no significance claims are made.
- The new-recordings set is unbalanced and mostly labelled from file titles.
- Only single-label prediction was evaluated.
- AST used a shortened recipe and was not tested on the new-recordings set.

The full write-up in Russian, with the per-class analysis and limitations, is in
[FULL_PIPELINE_RU.md](FULL_PIPELINE_RU.md).

## Reproducing

Install the dependencies with `python -m pip install -r requirements.txt`
(exact versions in `requirements-lock.txt`).

### Caches

After extracting UrbanSound8K, run from the repository root:

```sh
python src/build_cache.py --check --plot
python src/augment.py --check
python src/augment.py --time 20
python src/augment.py --listening --figure
```

The defaults are `/content/UrbanSound8K` for the extracted dataset and
`/content/drive/MyDrive/csci494` for generated artifacts (Colab). For local use,
supply `--audio_root`, `--cache` and `--figures` explicitly. To build missing
caches, run `python src/build_cache.py`, then
`python src/augment.py --folds 1 2 3 4 5 6 7 8 9 10`. Both builders use two
workers by default and skip completed folds. Every augmented array follows the
row order of the cache indexes.

### Training and evaluation

```sh
python src/train.py --condition core pitch stretch --test_fold 1 2 3 4 5 6 7 8 9 10
python src/svm_baseline.py --audio_root /path/to/UrbanSound8K/audio   # SVM reference, skips done folds
python src/aggregate.py --results results --out figures             # all tables and figures
python scripts/plot_overview.py                                     # macro-F1 overview figure
python src/salience_eval.py                                         # per-clip predictions + salience
python src/external_report.py                                       # external-set table and figures
python tests/test_metrics.py                                        # re-check every results file
```

The SVM reference can also be run with the
[Kaggle CPU notebook](notebooks/UrbanSound8K_SVM_Kaggle.ipynb). The waveform
mixture datasets and their commands are described in [MIXES.md](MIXES.md).

### Architecture study

The nine-configuration study is described in [EXPERIMENTS.md](EXPERIMENTS.md).
Hosted GPU entry points are [Kaggle](notebooks/UrbanSound8K_CNN_Study_Kaggle.ipynb)
and [Colab](notebooks/UrbanSound8K_CNN_Study.ipynb).

### Fine-tuned transformer (AST)

[`src/ast_finetune.py`](src/ast_finetune.py) fine-tunes AST under the same
ten-fold protocol and writes `results/AST/fold{k}.json`. Run it on Kaggle with
[UrbanSound8K_AST_Kaggle.ipynb](notebooks/UrbanSound8K_AST_Kaggle.ipynb): attach the
`chrisfilo/urbansound8k` dataset, choose GPU T4 x2, turn Internet on, then Save & Run All.
Two folds train at once, one per GPU. After changing the script, regenerate the
notebook with `python scripts/generate_kaggle_ast_notebook.py`. Locally (needs
`transformers` and a CUDA build of PyTorch):

```sh
python src/ast_finetune.py features --metadata /path/UrbanSound8K.csv --audio_dir /path/audio
python src/ast_finetune.py train --test_fold 1 --limit 64 --epochs 1   # smoke test
python src/ast_finetune.py train --test_fold 1 2 3 4 5 6 7 8 9 10
```

## Repository layout

```
src/                                  preprocessing, augmentation, mixtures, training, evaluation
scripts/                              notebook generators, overview plot, artifact checks
notebooks/                            Kaggle and Colab entry points
tests/                                pipeline and metric checks
results/<condition>/fold{k}.json      one file per CNN run (test metrics, curves, settings)
results/SVM/, results/PANNs/, results/AST/   reference models
results/predictions/<condition>/      per-clip test predictions with salience
results/salience_summary.csv          accuracy on foreground / background clips, per fold
results/external/                     the same CNN models on the new-recordings test set
results/reproducibility/              repeat run of core, identical weights
results/cnnStudyKaggle/               architecture study (separate protocol)
figures/, figures/external/           tables and figures
logs/                                 raw training and evaluation logs
```
