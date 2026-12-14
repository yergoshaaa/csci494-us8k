# External validation: US8K fold models on external_us8k

Manifest SHA-256 `76b9a5d987309a25be43c72edbfecc520c9117d85821747d4a962862f3c94925`.

2011 clips from 1943 source recordings, 10 classes. Every condition is scored by its 10 fold models; mean ± sample SD over those 10 models. Top-1 over all 10 outputs. Class support is reported below. Differences are descriptive, not significance tests (the fold models share training data).

## Main table

| Condition | US8K accuracy % | US8K macro-F1 % | External accuracy % | External macro-F1 % | External hits (of 2011, mean) | Ensemble accuracy % | Ensemble macro-F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| core | 72.35 ± 5.51 | 73.79 ± 5.92 | 61.07 ± 2.37 | 51.51 ± 2.06 | 1228.2 | 64.69 | 55.13 |
| coreBCE | 74.17 ± 5.37 | 75.57 ± 4.14 | 61.37 ± 1.77 | 51.69 ± 1.45 | 1234.1 | 63.85 | 54.35 |
| pitch | 73.57 ± 5.59 | 74.45 ± 5.28 | 62.06 ± 1.53 | 52.75 ± 1.37 | 1248.0 | 64.99 | 55.29 |
| stretch | 72.57 ± 5.84 | 73.23 ± 5.76 | 61.09 ± 1.64 | 51.03 ± 1.45 | 1228.5 | 64.50 | 54.25 |
| pitchStretch | 72.81 ± 7.05 | 74.70 ± 5.67 | 60.99 ± 2.99 | 52.11 ± 2.10 | 1226.5 | 65.19 | 55.41 |
| mix2 | 72.82 ± 4.53 | 73.37 ± 4.26 | 62.35 ± 1.55 | 53.59 ± 1.65 | 1253.8 | 65.99 | 57.50 |
| mix2Aug | 72.70 ± 5.43 | 73.74 ± 5.05 | 61.24 ± 2.09 | 52.51 ± 1.87 | 1231.6 | 64.79 | 56.03 |
| mix3 | 73.10 ± 5.45 | 73.93 ± 4.52 | 61.94 ± 1.45 | 52.38 ± 1.55 | 1245.6 | 65.34 | 56.25 |
| mix2Gaussian | 70.33 ± 5.64 | 71.82 ± 5.28 | 59.59 ± 2.88 | 50.98 ± 2.34 | 1198.4 | 63.85 | 54.96 |

Ensemble = mean softmax of the 10 fold models (secondary; not used to choose anything).

## Paired differences against core (same fold k)

| Comparison | Set | Mean Δ macro-F1 (pp) | Folds improved | Mean Δ accuracy (pp) |
|---|---|---:|---:|---:|
| coreBCE − core | US8K | +1.79 | 5 of 10 (ties 0) | +1.82 |
| coreBCE − core | External | +0.18 | 4 of 10 (ties 0) | +0.29 |
| pitch − core | US8K | +0.66 | 4 of 10 (ties 0) | +1.21 |
| pitch − core | External | +1.24 | 8 of 10 (ties 0) | +0.98 |
| stretch − core | US8K | -0.56 | 4 of 10 (ties 0) | +0.22 |
| stretch − core | External | -0.48 | 3 of 10 (ties 0) | +0.01 |
| pitchStretch − core | US8K | +0.91 | 4 of 10 (ties 0) | +0.46 |
| pitchStretch − core | External | +0.60 | 6 of 10 (ties 0) | -0.08 |
| mix2 − core | US8K | -0.42 | 3 of 10 (ties 0) | +0.47 |
| mix2 − core | External | +2.08 | 8 of 10 (ties 0) | +1.27 |
| mix2Aug − core | US8K | -0.04 | 5 of 10 (ties 0) | +0.35 |
| mix2Aug − core | External | +1.00 | 5 of 10 (ties 0) | +0.17 |
| mix3 − core | US8K | +0.14 | 4 of 10 (ties 0) | +0.74 |
| mix3 − core | External | +0.87 | 6 of 10 (ties 0) | +0.87 |
| mix2Gaussian − core | US8K | -1.97 | 2 of 10 (ties 0) | -2.02 |
| mix2Gaussian − core | External | -0.53 | 3 of 10 (ties 0) | -1.48 |

## Paired differences against coreBCE (same fold k)

| Comparison | Set | Mean Δ macro-F1 (pp) | Folds improved | Mean Δ accuracy (pp) |
|---|---|---:|---:|---:|
| core − coreBCE | US8K | -1.79 | 5 of 10 (ties 0) | -1.82 |
| core − coreBCE | External | -0.18 | 6 of 10 (ties 0) | -0.29 |
| pitch − coreBCE | US8K | -1.13 | 3 of 10 (ties 0) | -0.61 |
| pitch − coreBCE | External | +1.06 | 8 of 10 (ties 0) | +0.69 |
| stretch − coreBCE | US8K | -2.34 | 3 of 10 (ties 0) | -1.60 |
| stretch − coreBCE | External | -0.66 | 3 of 10 (ties 0) | -0.28 |
| pitchStretch − coreBCE | US8K | -0.87 | 3 of 10 (ties 0) | -1.36 |
| pitchStretch − coreBCE | External | +0.41 | 5 of 10 (ties 0) | -0.38 |
| mix2 − coreBCE | US8K | -2.20 | 3 of 10 (ties 0) | -1.35 |
| mix2 − coreBCE | External | +1.89 | 8 of 10 (ties 0) | +0.98 |
| mix2Aug − coreBCE | US8K | -1.83 | 5 of 10 (ties 0) | -1.47 |
| mix2Aug − coreBCE | External | +0.81 | 8 of 10 (ties 0) | -0.12 |
| mix3 − coreBCE | US8K | -1.65 | 3 of 10 (ties 0) | -1.08 |
| mix3 − coreBCE | External | +0.69 | 6 of 10 (ties 0) | +0.57 |
| mix2Gaussian − coreBCE | US8K | -3.75 | 1 of 10 (ties 0) | -3.84 |
| mix2Gaussian − coreBCE | External | -0.71 | 3 of 10 (ties 0) | -1.78 |

## US8K re-scoring check

Each checkpoint re-scores its own US8K test fold before the external set. 81 of 90 runs reproduce the stored test accuracy exactly; the tolerance is 1 clip.

| Run | Clip difference | Stored accuracy | Re-scored accuracy | Passed |
|---|---:|---:|---:|---|
| coreBCE fold 3 | 1 | 0.62811 | 0.62703 | yes |
| coreBCE fold 7 | 1 | 0.79475 | 0.79356 | yes |
| pitch fold 2 | 1 | 0.74775 | 0.74887 | yes |
| stretch fold 2 | 1 | 0.73761 | 0.73874 | yes |
| stretch fold 7 | 1 | 0.72434 | 0.72554 | yes |
| mix2Aug fold 4 | 1 | 0.74040 | 0.73939 | yes |
| mix2Aug fold 5 | 2 | 0.77350 | 0.77564 | no |
| mix3 fold 4 | 2 | 0.75758 | 0.75556 | no |
| mix3 fold 10 | 1 | 0.73477 | 0.73596 | yes |

A difference of a few clips comes from near-ties between the top two classes, which can flip between the GPU used for training and the device used here. A wrong checkpoint or wrong normalisation shifts dozens of clips.

## Per-class F1 on the external set (mean over 10 fold models, %)

| Class | Clips | core | coreBCE | pitch | stretch | pitchStretch | mix2 | mix2Aug | mix3 | mix2Gaussian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| air_conditioner | 82 | 33.4 | 31.9 | 36.5 | 29.5 | 32.8 | 35.8 | 38.7 | 37.5 | 35.6 |
| car_horn | 117 | 46.9 | 48.0 | 47.5 | 45.7 | 47.9 | 54.2 | 54.6 | 55.7 | 53.7 |
| children_playing | 78 | 54.5 | 54.5 | 54.4 | 55.5 | 57.0 | 60.3 | 55.0 | 54.9 | 52.0 |
| dog_bark | 385 | 81.9 | 83.1 | 82.1 | 81.4 | 81.9 | 83.7 | 80.7 | 82.9 | 81.0 |
| drilling | 211 | 58.5 | 59.2 | 58.3 | 58.9 | 56.2 | 58.2 | 56.1 | 57.3 | 55.5 |
| engine_idling | 230 | 44.1 | 43.1 | 49.2 | 45.2 | 45.4 | 48.0 | 45.1 | 45.0 | 40.6 |
| gun_shot | 437 | 84.6 | 85.9 | 85.1 | 85.3 | 83.6 | 84.3 | 83.3 | 85.2 | 82.9 |
| jackhammer | 36 | 29.8 | 29.4 | 30.1 | 27.3 | 30.9 | 31.9 | 26.8 | 25.7 | 27.1 |
| siren | 399 | 54.5 | 53.6 | 53.1 | 54.1 | 54.6 | 49.6 | 52.0 | 51.0 | 50.8 |
| street_music | 36 | 26.9 | 28.2 | 31.1 | 27.4 | 30.8 | 29.8 | 32.8 | 28.7 | 30.5 |

## By label basis (mean ± SD over 10 fold models, %)

Macro-F1 and balanced accuracy (mean recall) use only the classes present in the subset. In a subset with one to three classes precision is close to 1 by construction, so read accuracy / balanced accuracy there, not macro-F1.

| Subset | Clips | Classes | core acc | core macro-F1 | core bal. acc | coreBCE acc | coreBCE macro-F1 | coreBCE bal. acc | pitch acc | pitch macro-F1 | pitch bal. acc | stretch acc | stretch macro-F1 | stretch bal. acc | pitchStretch acc | pitchStretch macro-F1 | pitchStretch bal. acc | mix2 acc | mix2 macro-F1 | mix2 bal. acc | mix2Aug acc | mix2Aug macro-F1 | mix2Aug bal. acc | mix3 acc | mix3 macro-F1 | mix3 bal. acc | mix2Gaussian acc | mix2Gaussian macro-F1 | mix2Gaussian bal. acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all clips | 2011 | 10 | 61.07 ± 2.37 | 51.51 ± 2.06 | 60.16 ± 1.88 | 61.37 ± 1.77 | 51.70 ± 1.45 | 60.77 ± 1.31 | 62.06 ± 1.53 | 52.75 ± 1.37 | 61.92 ± 1.30 | 61.09 ± 1.64 | 51.03 ± 1.45 | 59.70 ± 1.32 | 60.99 ± 2.99 | 52.11 ± 2.10 | 60.34 ± 1.97 | 62.35 ± 1.55 | 53.59 ± 1.65 | 62.13 ± 0.99 | 61.24 ± 2.09 | 52.51 ± 1.87 | 62.15 ± 1.53 | 61.94 ± 1.45 | 52.38 ± 1.55 | 60.81 ± 1.64 | 59.59 ± 2.88 | 50.98 ± 2.34 | 60.64 ± 1.50 |
| verified labels (FSD50K, ESC-50, MAVD) | 596 | 6 | 63.71 ± 4.03 | 64.96 ± 4.09 | 58.00 ± 4.11 | 63.81 ± 2.74 | 64.82 ± 2.94 | 57.61 ± 2.84 | 64.35 ± 2.15 | 65.76 ± 2.25 | 59.38 ± 3.27 | 63.98 ± 2.41 | 65.03 ± 2.13 | 58.58 ± 2.49 | 62.87 ± 4.01 | 64.50 ± 2.78 | 58.08 ± 4.08 | 65.65 ± 2.63 | 66.70 ± 2.89 | 59.92 ± 3.34 | 63.31 ± 3.37 | 64.67 ± 4.47 | 57.98 ± 4.16 | 65.42 ± 2.59 | 66.04 ± 3.75 | 59.75 ± 3.34 | 61.26 ± 3.85 | 62.59 ± 3.50 | 55.79 ± 3.84 |
| weak labels (source title) | 1415 | 10 | 59.96 ± 1.97 | 53.48 ± 1.76 | 60.56 ± 1.81 | 60.34 ± 1.57 | 53.83 ± 1.30 | 61.43 ± 1.18 | 61.10 ± 1.45 | 54.72 ± 1.26 | 62.53 ± 1.57 | 59.87 ± 1.45 | 52.92 ± 1.35 | 60.26 ± 1.46 | 60.20 ± 2.60 | 54.15 ± 2.10 | 60.88 ± 2.12 | 60.95 ± 1.28 | 55.27 ± 1.35 | 63.04 ± 1.00 | 60.37 ± 1.67 | 54.66 ± 1.46 | 63.14 ± 1.56 | 60.47 ± 1.27 | 53.89 ± 1.42 | 61.52 ± 1.74 | 58.89 ± 2.72 | 53.33 ± 2.33 | 61.71 ± 1.64 |
|   of which ESC-50 class | 34 | 3 | 50.59 ± 6.32 | 61.54 ± 4.38 | 54.00 ± 4.49 | 49.71 ± 4.48 | 62.76 ± 4.73 | 54.00 ± 3.15 | 48.53 ± 4.65 | 59.88 ± 5.01 | 54.61 ± 3.91 | 48.82 ± 3.45 | 60.48 ± 2.82 | 54.25 ± 3.72 | 50.59 ± 4.56 | 61.64 ± 4.90 | 56.52 ± 3.82 | 49.12 ± 3.68 | 66.24 ± 5.08 | 58.85 ± 5.76 | 47.65 ± 4.11 | 58.30 ± 7.26 | 55.52 ± 5.78 | 52.06 ± 6.66 | 65.49 ± 4.75 | 57.98 ± 4.31 | 49.41 ± 9.07 | 63.43 ± 6.93 | 56.61 ± 7.51 |
|   of which FSD50K human label | 487 | 5 | 69.53 ± 3.56 | 71.79 ± 2.91 | 64.03 ± 3.06 | 70.29 ± 2.14 | 72.25 ± 1.44 | 64.30 ± 1.92 | 69.45 ± 2.29 | 71.88 ± 1.92 | 64.48 ± 2.44 | 69.40 ± 2.30 | 71.25 ± 2.26 | 64.06 ± 2.15 | 68.40 ± 3.75 | 71.09 ± 2.86 | 64.01 ± 3.55 | 71.38 ± 2.77 | 73.42 ± 1.84 | 65.45 ± 3.39 | 69.61 ± 2.37 | 72.42 ± 2.40 | 64.70 ± 2.84 | 71.83 ± 1.75 | 73.56 ± 2.01 | 66.39 ± 2.47 | 68.19 ± 3.26 | 71.04 ± 2.36 | 63.31 ± 2.89 |
|   of which official event intervals | 75 | 1 | 31.87 ± 12.93 | 46.94 ± 15.88 | 31.87 ± 12.93 | 28.13 ± 16.13 | 41.53 ± 21.16 | 28.13 ± 16.13 | 38.40 ± 14.78 | 54.11 ± 14.42 | 38.40 ± 14.78 | 35.60 ± 11.76 | 51.57 ± 12.09 | 35.60 ± 11.76 | 32.53 ± 11.16 | 48.08 ± 13.47 | 32.53 ± 11.16 | 36.00 ± 18.14 | 50.45 ± 20.86 | 36.00 ± 18.14 | 29.47 ± 19.65 | 42.53 ± 22.22 | 29.47 ± 19.65 | 29.87 ± 13.32 | 44.55 ± 15.75 | 29.87 ± 13.32 | 21.60 ± 11.94 | 34.04 ± 16.86 | 21.60 ± 11.94 |

## External accuracy by source collection (mean over 10 fold models, %)

| Source | Clips | core | coreBCE | pitch | stretch | pitchStretch | mix2 | mix2Aug | mix3 | mix2Gaussian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BBC | 259 | 55.2 | 55.3 | 54.1 | 54.5 | 54.3 | 55.4 | 53.5 | 56.6 | 53.4 |
| ESC-50 | 34 | 50.6 | 49.7 | 48.5 | 48.8 | 50.6 | 49.1 | 47.6 | 52.1 | 49.4 |
| MAVD | 75 | 31.9 | 28.1 | 38.4 | 35.6 | 32.5 | 36.0 | 29.5 | 29.9 | 21.6 |
| WavCaps-Freesound | 1643 | 63.5 | 64.1 | 64.7 | 63.5 | 63.6 | 64.9 | 64.2 | 64.5 | 62.5 |

## Pooled confusion matrix, condition core (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 390 | 2 | 35 | 28 | 71 | 144 | 10 | 49 | 23 | 68 |
| 1 car_horn | 65 | 460 | 74 | 114 | 87 | 82 | 6 | 19 | 32 | 231 |
| 2 children_playing | 17 | 0 | 624 | 48 | 3 | 8 | 1 | 0 | 10 | 69 |
| 3 dog_bark | 65 | 7 | 207 | 3228 | 70 | 64 | 47 | 6 | 65 | 91 |
| 4 drilling | 97 | 24 | 117 | 128 | 1198 | 160 | 76 | 162 | 19 | 129 |
| 5 engine_idling | 555 | 21 | 167 | 80 | 128 | 932 | 14 | 238 | 62 | 103 |
| 6 gun_shot | 119 | 7 | 121 | 218 | 125 | 198 | 3359 | 170 | 18 | 35 |
| 7 jackhammer | 32 | 0 | 0 | 9 | 55 | 61 | 8 | 177 | 1 | 17 |
| 8 siren | 203 | 256 | 220 | 186 | 255 | 242 | 34 | 22 | 1599 | 973 |
| 9 street_music | 7 | 1 | 32 | 3 | 1 | 1 | 0 | 0 | 0 | 315 |

## Pooled confusion matrix, condition coreBCE (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 430 | 2 | 29 | 24 | 78 | 127 | 12 | 48 | 18 | 52 |
| 1 car_horn | 128 | 487 | 62 | 96 | 74 | 80 | 7 | 26 | 16 | 194 |
| 2 children_playing | 46 | 1 | 645 | 40 | 4 | 5 | 0 | 1 | 4 | 34 |
| 3 dog_bark | 108 | 6 | 193 | 3238 | 78 | 53 | 47 | 9 | 43 | 75 |
| 4 drilling | 108 | 28 | 127 | 113 | 1217 | 145 | 79 | 178 | 18 | 97 |
| 5 engine_idling | 683 | 39 | 139 | 48 | 146 | 874 | 16 | 227 | 41 | 87 |
| 6 gun_shot | 161 | 4 | 105 | 159 | 126 | 169 | 3443 | 163 | 14 | 26 |
| 7 jackhammer | 42 | 0 | 1 | 10 | 51 | 61 | 11 | 173 | 1 | 10 |
| 8 siren | 253 | 288 | 263 | 211 | 244 | 134 | 30 | 47 | 1524 | 996 |
| 9 street_music | 7 | 0 | 34 | 2 | 5 | 1 | 0 | 1 | 0 | 310 |

## Pooled confusion matrix, condition pitch (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 425 | 0 | 27 | 16 | 63 | 167 | 14 | 41 | 24 | 43 |
| 1 car_horn | 53 | 515 | 94 | 104 | 89 | 102 | 5 | 10 | 21 | 177 |
| 2 children_playing | 15 | 0 | 671 | 31 | 2 | 4 | 0 | 0 | 14 | 43 |
| 3 dog_bark | 58 | 13 | 273 | 3150 | 74 | 62 | 55 | 5 | 78 | 82 |
| 4 drilling | 91 | 31 | 112 | 110 | 1221 | 178 | 66 | 193 | 24 | 84 |
| 5 engine_idling | 581 | 20 | 105 | 68 | 119 | 1076 | 8 | 196 | 52 | 75 |
| 6 gun_shot | 76 | 10 | 142 | 162 | 151 | 175 | 3390 | 184 | 33 | 47 |
| 7 jackhammer | 36 | 0 | 2 | 9 | 53 | 69 | 9 | 172 | 3 | 7 |
| 8 siren | 181 | 415 | 277 | 180 | 303 | 199 | 31 | 20 | 1548 | 836 |
| 9 street_music | 7 | 1 | 34 | 1 | 4 | 0 | 0 | 0 | 1 | 312 |

## Pooled confusion matrix, condition stretch (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 304 | 2 | 29 | 26 | 64 | 182 | 20 | 80 | 53 | 60 |
| 1 car_horn | 49 | 460 | 68 | 118 | 76 | 86 | 12 | 25 | 28 | 248 |
| 2 children_playing | 13 | 0 | 640 | 33 | 2 | 8 | 5 | 0 | 18 | 61 |
| 3 dog_bark | 44 | 14 | 236 | 3163 | 68 | 72 | 79 | 14 | 74 | 86 |
| 4 drilling | 73 | 29 | 111 | 108 | 1211 | 162 | 62 | 227 | 31 | 96 |
| 5 engine_idling | 458 | 17 | 117 | 60 | 152 | 969 | 25 | 278 | 96 | 128 |
| 6 gun_shot | 70 | 5 | 128 | 156 | 137 | 186 | 3438 | 169 | 22 | 59 |
| 7 jackhammer | 26 | 0 | 0 | 11 | 54 | 61 | 10 | 182 | 5 | 11 |
| 8 siren | 171 | 316 | 177 | 261 | 231 | 211 | 37 | 24 | 1603 | 959 |
| 9 street_music | 2 | 4 | 29 | 0 | 6 | 4 | 0 | 0 | 0 | 315 |

## Pooled confusion matrix, condition pitchStretch (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 447 | 1 | 21 | 14 | 68 | 137 | 12 | 43 | 27 | 50 |
| 1 car_horn | 85 | 477 | 54 | 135 | 78 | 92 | 3 | 18 | 32 | 196 |
| 2 children_playing | 29 | 0 | 593 | 58 | 2 | 9 | 1 | 1 | 34 | 53 |
| 3 dog_bark | 85 | 8 | 168 | 3240 | 67 | 51 | 51 | 9 | 90 | 81 |
| 4 drilling | 150 | 33 | 105 | 119 | 1205 | 132 | 54 | 197 | 26 | 89 |
| 5 engine_idling | 733 | 23 | 75 | 72 | 136 | 931 | 4 | 198 | 52 | 76 |
| 6 gun_shot | 197 | 5 | 140 | 173 | 202 | 155 | 3262 | 161 | 23 | 52 |
| 7 jackhammer | 44 | 0 | 4 | 10 | 47 | 63 | 6 | 177 | 3 | 6 |
| 8 siren | 244 | 270 | 163 | 268 | 362 | 176 | 20 | 22 | 1624 | 841 |
| 9 street_music | 5 | 5 | 26 | 2 | 9 | 0 | 0 | 0 | 4 | 309 |

## Pooled confusion matrix, condition mix2 (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 415 | 8 | 19 | 10 | 86 | 150 | 20 | 29 | 24 | 59 |
| 1 car_horn | 77 | 638 | 41 | 60 | 53 | 97 | 37 | 20 | 23 | 124 |
| 2 children_playing | 60 | 5 | 583 | 27 | 6 | 11 | 14 | 0 | 10 | 64 |
| 3 dog_bark | 85 | 27 | 164 | 3134 | 81 | 97 | 91 | 5 | 60 | 106 |
| 4 drilling | 72 | 65 | 38 | 80 | 1229 | 177 | 157 | 159 | 22 | 111 |
| 5 engine_idling | 536 | 21 | 75 | 52 | 164 | 1051 | 69 | 179 | 68 | 85 |
| 6 gun_shot | 83 | 23 | 71 | 130 | 112 | 163 | 3592 | 176 | 6 | 14 |
| 7 jackhammer | 36 | 2 | 1 | 11 | 52 | 63 | 6 | 178 | 6 | 5 |
| 8 siren | 168 | 401 | 181 | 146 | 328 | 171 | 161 | 44 | 1396 | 994 |
| 9 street_music | 7 | 1 | 19 | 3 | 5 | 0 | 2 | 0 | 1 | 322 |

## Pooled confusion matrix, condition mix2Aug (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 438 | 6 | 22 | 15 | 66 | 131 | 20 | 52 | 18 | 52 |
| 1 car_horn | 61 | 638 | 72 | 78 | 52 | 72 | 23 | 25 | 23 | 126 |
| 2 children_playing | 23 | 0 | 655 | 21 | 4 | 4 | 7 | 2 | 8 | 56 |
| 3 dog_bark | 71 | 26 | 225 | 3158 | 78 | 60 | 54 | 14 | 66 | 98 |
| 4 drilling | 51 | 44 | 111 | 127 | 1158 | 154 | 117 | 227 | 18 | 103 |
| 5 engine_idling | 562 | 18 | 129 | 88 | 115 | 913 | 42 | 278 | 52 | 103 |
| 6 gun_shot | 54 | 17 | 131 | 236 | 133 | 128 | 3377 | 226 | 21 | 47 |
| 7 jackhammer | 38 | 1 | 7 | 15 | 42 | 58 | 5 | 183 | 5 | 6 |
| 8 siren | 130 | 432 | 276 | 262 | 372 | 128 | 84 | 41 | 1480 | 785 |
| 9 street_music | 6 | 0 | 29 | 3 | 4 | 1 | 1 | 0 | 0 | 316 |

## Pooled confusion matrix, condition mix3 (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 389 | 4 | 35 | 13 | 113 | 130 | 16 | 38 | 29 | 53 |
| 1 car_horn | 62 | 633 | 57 | 42 | 81 | 80 | 45 | 25 | 21 | 124 |
| 2 children_playing | 45 | 5 | 606 | 9 | 13 | 13 | 24 | 4 | 8 | 53 |
| 3 dog_bark | 65 | 33 | 219 | 3062 | 104 | 81 | 105 | 9 | 64 | 108 |
| 4 drilling | 42 | 53 | 65 | 66 | 1288 | 162 | 156 | 141 | 21 | 116 |
| 5 engine_idling | 484 | 17 | 127 | 40 | 260 | 918 | 65 | 229 | 64 | 96 |
| 6 gun_shot | 53 | 23 | 81 | 124 | 122 | 135 | 3645 | 151 | 7 | 29 |
| 7 jackhammer | 30 | 2 | 2 | 9 | 80 | 67 | 11 | 148 | 3 | 8 |
| 8 siren | 93 | 332 | 284 | 171 | 346 | 120 | 110 | 75 | 1452 | 1007 |
| 9 street_music | 4 | 1 | 24 | 2 | 6 | 0 | 6 | 1 | 1 | 315 |

## Pooled confusion matrix, condition mix2Gaussian (sum over 10 fold models; rows = true, columns = predicted; counts pooled across folds)

| true \ pred | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 air_conditioner | 454 | 10 | 42 | 12 | 107 | 96 | 13 | 30 | 11 | 45 |
| 1 car_horn | 88 | 616 | 86 | 68 | 88 | 59 | 19 | 22 | 17 | 107 |
| 2 children_playing | 51 | 5 | 631 | 23 | 7 | 6 | 12 | 2 | 2 | 41 |
| 3 dog_bark | 88 | 58 | 263 | 3040 | 115 | 77 | 71 | 15 | 35 | 88 |
| 4 drilling | 89 | 57 | 102 | 86 | 1237 | 125 | 104 | 174 | 17 | 119 |
| 5 engine_idling | 684 | 31 | 151 | 75 | 185 | 775 | 30 | 251 | 29 | 89 |
| 6 gun_shot | 99 | 31 | 156 | 146 | 207 | 151 | 3329 | 212 | 7 | 32 |
| 7 jackhammer | 47 | 2 | 5 | 7 | 58 | 54 | 3 | 172 | 5 | 7 |
| 8 siren | 144 | 322 | 335 | 218 | 375 | 124 | 70 | 53 | 1418 | 931 |
| 9 street_music | 5 | 1 | 32 | 3 | 7 | 0 | 0 | 0 | 0 | 312 |
