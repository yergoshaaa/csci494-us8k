# UrbanSound8K MFCC + RBF-SVM

A Kaggle CPU run evaluated all 8,732 clips across the ten official
test folds on CPU. Each split used eight training folds and the next fold for
validation. Twenty MFCCs on mono 22,050 Hz audio yielded 40 features per clip.
Feature extraction used the original clip durations. The scaler was fitted on
training data only. Validation macro-F1
selected `C` from `{1, 10, 100}`, and the selected RBF-SVM was refitted on the
same eight folds before test evaluation.

## Test results

Mean ± sample standard deviation over the ten test folds.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| **RBF-SVM** | 63.04 ± 3.71% | 64.25 ± 3.74% |
| [Kaggle CNN baseline](../cnnStudyKaggle/README.md) | 74.15 ± 5.51% | 75.46 ± 4.61% |
| [CNN core (originals)](../core/) | 72.35 ± 5.51% | 73.79 ± 5.92% |
| [CNN pitch](../pitch/) | 73.57 ± 5.59% | 74.45 ± 5.28% |
| [CNN stretch](../stretch/) | 72.57 ± 5.84% | 73.23 ± 5.76% |

The core, pitch and stretch rows are the original augmentation experiment. The paired
comparison below uses the baseline from the Kaggle architecture study.

The Kaggle CNN baseline exceeded the SVM by **11.21 percentage
points** in mean test macro-F1 and scored higher on **10/10** folds.

| Test fold | Selected C | SVM macro-F1 | CNN macro-F1 | CNN − SVM |
| ---: | ---: | ---: | ---: | ---: |
| [1](fold1.json) | 1 | 63.22% | 71.53% | +8.31 pp |
| [2](fold2.json) | 1 | 62.09% | 77.86% | +15.77 pp |
| [3](fold3.json) | 1 | 61.70% | 67.09% | +5.40 pp |
| [4](fold4.json) | 1 | 62.17% | 75.70% | +13.53 pp |
| [5](fold5.json) | 1 | 68.89% | 80.62% | +11.72 pp |
| [6](fold6.json) | 1 | 61.58% | 75.08% | +13.50 pp |
| [7](fold7.json) | 1 | 65.57% | 72.73% | +7.16 pp |
| [8](fold8.json) | 10 | 59.17% | 72.60% | +13.42 pp |
| [9](fold9.json) | 1 | 67.14% | 79.43% | +12.29 pp |
| [10](fold10.json) | 1 | 70.95% | 81.92% | +10.96 pp |

The runner verified all ten fold indexes against the CNN study manifest,
including clip names, labels and row order. Each fold JSON includes the
validation grid scores, per-class F1 and confusion matrix. The Kaggle ZIP
also includes the ten MFCC feature arrays.

The Kaggle runner is [src/svm_kaggle.py](../../src/svm_kaggle.py). The notebook
export writes it to `src/svm_baseline.py` inside its temporary work directory,
matching the staged source path in the version 1 manifest.

Librosa warned when a clip was shorter than its default 2,048-sample FFT window.
All 8,732 clips produced finite feature vectors and were evaluated.

[Summary](summary.json) · [Environment](manifest.json) · [Run provenance](provenance.json)
