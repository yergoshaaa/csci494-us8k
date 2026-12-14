# Waveform mixing on UrbanSound8K

The experiment compares the original training clips (condition `core`), the team's
single-clip pitch/time augmentation (`pitchStretch`), and mixtures of two original
waveforms (`mix2`). Each mixed clip gets one positive binary label for every
selected sound. Accuracy and macro-F1 on the original test clips measure
single-label classification. Detecting simultaneous events would require a
separate multi-label evaluation set.

| Dataset | Examples in each cache partition | Content |
| --- | ---: | --- |
| `mix2` | 45 pairs × 20 = 900 | Two original waveforms |
| `mix2Aug` | 900 | Same source clips, pair order and levels as `mix2`, with a seeded pitch or time transform per source |
| `mix3` | 120 triples × 8 = 960 | Three original waveforms |
| `mix2Gaussian` | 900 | Same saved clean mixtures, with seeded white Gaussian noise at 10–20 dB signal-to-noise ratio |

The builder also accepts `mix4` through `mix10` and a custom number of examples
per class combination. The ten cache partitions correspond to the ten official
folds. Each run reads mixtures from its eight training folds. Both parents of
a pair belong to the same fold. Mixtures exclude the five recording IDs
present in multiple official folds. Original clips keep their official assignments.

## Open the data

For the packaged handoff, extract `UrbanSound8K_core.zip` into one folder.
It contains the runner, original features and `mix2`. Extract
`UrbanSound8K_pitchStretch.zip` into the same folder to enable condition `pitchStretch`.
Optional `mix3`, `mix2Aug` and `mix2Gaussian` archives add their respective
conditions to that folder. All training inputs are precomputed.

Extract a prepared cache beside `src/` or pass its location via `--cache`.
Each `cache/<dataset>/fold<k>/` contains:

- `audio/*.wav` — four seconds of mono PCM16 at 22,050 Hz.
- `logmel.npy` — float16 features of shape `[examples, 64, 173]`, computed from the saved waveform's PCM values.
- `targets.npy` — binary uint8 labels of shape `[examples, 10]`, in UrbanSound8K class ID order.
- `manifest.csv` — the WAV filename, fold, source filenames, class IDs, relative RMS levels and source transforms in feature-row order. Noisy rows also record the SNR.
- `settings.json` — class names, seed, recipe version and example count.

The dataset root includes `waveform_example.png`, `class_pair_balance.png`,
the counts as CSV and `audit.json` with the split for each run. Each cell
on the balance figure counts mixtures that contain the two named classes.
Both halves of this symmetric table show the same combinations.
For two-source datasets, `all_45_pairs.png` shows one real spectrogram per pair.

## Generate the datasets

Install the project requirements. Extract the [official WAV archive](https://zenodo.org/records/1203745)
under `data/UrbanSound8K/`. The existing original feature cache and indexes
go in `cache/orig/` and `cache/index/`. The team's augmented feature caches
go in `cache/pitch/` and `cache/stretch/`.

```sh
python src/build_mixes.py --kind mix2
python src/check_mixes.py --kind mix2
python src/build_mixes.py --kind mix2Aug
python src/build_mixes.py --kind mix3
python src/build_mixes.py --kind mix2Gaussian
```

Run `check_mixes.py --kind <dataset>` after each build. Both scripts accept
`--audio-root` and `--cache`. To extend the clean dataset, set `--per-group`
and choose a separate cache directory for the new size. For a matching noisy
dataset, pass the same seed and group size as the clean build.

The generator loads full waveforms. Optional pitch or stretch is applied
before centering and cropping or padding to four seconds. It matches the RMS
over these four seconds, then assigns each additional source a relative level
drawn uniformly from −6 to +6 dB against a reference source. In a pair the
first source is the reference. For three or more sounds the reference rotates
randomly to avoid a class-order bias. The generator sums the waveforms and
applies one common gain to leave peak headroom. A spectrogram uses the peak
of its own clip as the dB reference.

## Training entry point

For a future training run, `src/train.py` accepts `--condition core pitchStretch mix2`
and optional `mix2Aug`, `mix3`, or `mix2Gaussian`. Select all ten test folds
with `--test_fold 1 2 3 4 5 6 7 8 9 10`. Use a separate output directory via
`--out` when comparing fresh runs. For example, after unpacking both primary
archives, run these commands from the directory containing `src/`. The
`--allow_dirty` flag also permits a portable package without Git metadata.

```sh
python -m pip install -r requirements.txt
python src/train.py --condition core pitchStretch mix2 --test_fold 1 2 3 4 5 6 7 8 9 10 --out experiments/waveformComparison --allow_dirty
```

The mixture conditions keep the same number of batches per epoch as the
baseline. Each training example has a 50% chance of being replaced by a
uniform draw from the balanced mixture pool. The loader returns float targets
for `BCEWithLogitsLoss`: one positive for an original clip, multiple positives
for a mixture. Normalization uses training originals only. Validation and test
use unmodified originals and the highest-scoring class for comparable metrics.
The single-clip `core` and `pitchStretch` conditions use cross-entropy, so this comparison
measures the combined change in training inputs and objective.
