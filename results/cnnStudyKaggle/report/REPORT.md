# UrbanSound8K CNN architecture and training study

Status: **90/90 trained runs; 90/90 test evaluations**. Every performance value comes from completed measured runs.

Condition A, original audio only. 100 epochs, batch 64, Adam; seed 1000 + test fold. Test fold k, validation k%10+1, other eight folds train. Normalization uses training originals only. Best validation macro-F1 selects the checkpoint; ties keep the earliest epoch. Configuration selection is frozen from validation before test evaluation.

The shared baseline appears once. Depth adds/removes the final block. Dropout is after global average pooling, before the classifier.

| Configuration | Channels | Dropout | LR | Parameters | Test macro-F1 (%) | Test accuracy (%) | Minutes/run | Hours/10 folds | Folds trained/tested |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline | [16, 32, 64, 128] | 0.0 | 0.001 | 98,922 | 75.46 ± 4.61 | 74.15 ± 5.51 | 7.24 ± 0.18 | 1.21 | 10/10; 10/10 |
| depth3 | [16, 32, 64] | 0.0 | 0.001 | 24,170 | 73.17 ± 3.57 | 72.51 ± 3.83 | 6.43 ± 0.17 | 1.07 | 10/10; 10/10 |
| depth5 | [16, 32, 64, 128, 256] | 0.0 | 0.001 | 395,882 | 75.12 ± 3.93 | 73.76 ± 4.53 | 7.79 ± 0.19 | 1.30 | 10/10; 10/10 |
| widthHalf | [8, 16, 32, 64] | 0.0 | 0.001 | 25,274 | 73.21 ± 5.59 | 71.87 ± 5.61 | 6.30 ± 0.17 | 1.05 | 10/10; 10/10 |
| widthDouble | [32, 64, 128, 256] | 0.0 | 0.001 | 391,370 | 75.15 ± 5.73 | 74.22 ± 6.18 | 12.80 ± 0.25 | 2.13 | 10/10; 10/10 |
| dropout02 | [16, 32, 64, 128] | 0.2 | 0.001 | 98,922 | 74.72 ± 5.06 | 73.49 ± 5.12 | 7.26 ± 0.17 | 1.21 | 10/10; 10/10 |
| dropout05 | [16, 32, 64, 128] | 0.5 | 0.001 | 98,922 | 74.99 ± 5.05 | 73.83 ± 5.78 | 7.27 ± 0.18 | 1.21 | 10/10; 10/10 |
| lr0001 | [16, 32, 64, 128] | 0.0 | 0.0001 | 98,922 | 74.54 ± 3.98 | 73.21 ± 4.20 | 7.25 ± 0.18 | 1.21 | 10/10; 10/10 |
| lr01 | [16, 32, 64, 128] | 0.0 | 0.01 | 98,922 | 73.43 ± 6.61 | 72.57 ± 6.96 | 7.25 ± 0.19 | 1.21 | 10/10; 10/10 |

Values are unweighted mean ± sample SD (ddof=1) across all ten folds. Incomplete rows stay pending. Measured training time includes optimizer steps and full training/validation diagnostics each epoch; it excludes loading, checkpoint I/O, interruptions and test evaluation. Pure optimizer time is also in comparison.csv. Compare runs on the same hardware/software.

## Convergence and overfitting

Loss, accuracy and macro-F1 are saved every epoch. Both training and validation metrics use eval mode on originals, matching BatchNorm/dropout behavior. Diverging losses or increasing metric gaps indicate overfitting. Online optimizer loss is recorded separately.

![Training and validation curves](training_validation_curves.png)

Dashed: train. Solid: validation. Shading: ±1 sample SD across available folds. Partial curves are labeled with their fold count.

- baseline: mean best epoch 69.8, train−val F1 gap at checkpoint 20.68 pp. Final validation loss exceeds its best-F1-epoch value in 9/10 folds.
- depth3: mean best epoch 67.4, train−val F1 gap at checkpoint 16.79 pp. Final validation loss exceeds its best-F1-epoch value in 10/10 folds.
- depth5: mean best epoch 50.3, train−val F1 gap at checkpoint 21.65 pp. Final validation loss exceeds its best-F1-epoch value in 8/10 folds.
- widthHalf: mean best epoch 76.3, train−val F1 gap at checkpoint 22.12 pp. Final validation loss exceeds its best-F1-epoch value in 9/10 folds.
- widthDouble: mean best epoch 62.6, train−val F1 gap at checkpoint 20.51 pp. Final validation loss exceeds its best-F1-epoch value in 9/10 folds.
- dropout02: mean best epoch 64.5, train−val F1 gap at checkpoint 20.35 pp. Final validation loss exceeds its best-F1-epoch value in 9/10 folds.
- dropout05: mean best epoch 51.1, train−val F1 gap at checkpoint 18.39 pp. Final validation loss exceeds its best-F1-epoch value in 10/10 folds.
- lr0001: mean best epoch 72.9, train−val F1 gap at checkpoint 19.66 pp. Final validation loss exceeds its best-F1-epoch value in 10/10 folds.
- lr01: mean best epoch 51.5, train−val F1 gap at checkpoint 18.85 pp. Final validation loss exceeds its best-F1-epoch value in 9/10 folds.

## Fold consistency and cost

The configuration selected using validation only is **widthDouble**. Test scores do not change that choice.

**depth3**: macro-F1 -2.28 pp (2/10 folds improve), accuracy -1.63 pp (3/10 improve), 0.24× parameters, 0.89× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**depth5**: macro-F1 -0.33 pp (5/10 folds improve), accuracy -0.38 pp (5/10 improve), 4.00× parameters, 1.08× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**widthHalf**: macro-F1 -2.25 pp (3/10 folds improve), accuracy -2.27 pp (4/10 improve), 0.26× parameters, 0.87× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**widthDouble**: macro-F1 -0.31 pp (4/10 folds improve), accuracy +0.07 pp (6/10 improve), 3.96× parameters, 1.77× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**dropout02**: macro-F1 -0.74 pp (3/10 folds improve), accuracy -0.66 pp (4/10 improve), 1.00× parameters, 1.00× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**dropout05**: macro-F1 -0.47 pp (2/10 folds improve), accuracy -0.32 pp (3/10 improve), 1.00× parameters, 1.00× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**lr0001**: macro-F1 -0.92 pp (3/10 folds improve), accuracy -0.93 pp (3/10 improve), 1.00× parameters, 1.00× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

**lr01**: macro-F1 -2.02 pp (4/10 folds improve), accuracy -1.58 pp (5/10 improve), 1.00× parameters, 1.00× training time. This does not meet the predeclared descriptive consistency rule: positive mean F1 change and at least 8/10 fold improvements.

The validation choice widthDouble lacks a consistent test gain (-0.31 pp, 4/10 folds). Additional size or training cost is not supported by consistent held-out improvement.

![Paired fold changes](paired_fold_changes.png)

![Size and training cost](size_time_tradeoff.png)

## Reproducibility and limits

Experiment identity: 881a8448f29aa90c76c99d95a13ca90dc847a89512d938e8ee97413ed6bda856. Linux-6.18.55+-x86_64-with-glibc2.39; Python 3.13.16; PyTorch 2.11.0+cu130; device cuda; x86_64; 2 CPU threads. Source snapshots, cache hashes, dependency versions, checkpoints and epoch histories are saved. Historical RTX 5080 baseline results stay separate from the current study.

The fixed rotating validation protocol follows the project. Folds share training data and use one matched seed per fold; comparisons are descriptive, not independent significance tests. This is not nested cross-validation: the global validation-selected winner does not have an independent nested estimate of model-selection performance. Test scores compare the preregistered grid; settings are not retuned after viewing them.

Five source recording IDs appear under different class labels in different predefined folds: 77751, 106905, 132016, 176638, 180937. The assignments match the soundata reference index and are preserved. Do not claim complete recording-ID separation.

Dataset fold guidance: [UrbanSound8K authors](https://urbansounddataset.weebly.com/urbansound8k.html).
