# Growth charts for learning curves

Code that forecasts how much a learning algorithm will gain from more labeled data. The learning curves of all algorithms trained on the same labels are scored against growth charts from earlier datasets, and the scores of the family give a forecast with a prediction interval.

The repository contains code only. The input data are public and are listed below, and all results are written to `results/`.

## Installation

Python 3.11 or later.

```
pip install -r requirements.txt
```

The family chart uses the published weights of TabPFN v2, and the comparison methods Chronos-2 and LC-PFN use their published weights.

## Input data

| Folder | Source |
|---|---|
| `external/LCDB-1.1` | https://github.com/learning-curve-research/LCDB-1.1 |
| `external/lcdb` | folder `lcdb` of the source package `lcdb` 0.1.0 on PyPI |
| `external/lcpfn` | Python package `lcpfn` 0.1.3 with its published weights |
| `external/images_texts/img` | `pathmnist.npz`, `octmnist.npz`, `tissuemnist.npz`, `organamnist.npz`, `bloodmnist.npz` and `dermamnist.npz` of MedMNIST v2 |
| `external/images_texts/txt` | Parquet files of AG News, IMDb, Emotion, DBpedia, Yahoo Answers and TweetEval emoji, with the names given in `images_texts_features.py` |

The environment variables `LCDB11`, `LCDB10`, `LCPFN` and `IMAGES_TEXTS` give other locations of the folders.

## Example

```
cd code
python example.py             # light version
python example.py --network   # family chart with TabPFN v2
```

The example needs LCDB 1.1 only. It trains six algorithms on up to 256 labeled images of handwritten digits and forecasts their errors at two and four times the labels.

## Experiments

```
bash code/run_all.sh
```

The script lists every step with its options, and each step can be started separately from the folder `code/`. The results of the boosted trees depend slightly on the linear algebra library, and the script therefore fixes its processor setting. On the image and text sets, the decision trees, forests and stochastic linear classifiers use random numbers with the default settings of scikit-learn, and their measured curves differ slightly between repetitions.

| File | Content |
|---|---|
| `lcdb11_data.py`, `lcdb10_data.py`, `forecasting_task.py` | learning curves, groups of related datasets, development data, folds, sizes and factors |
| `growth_chart.py` | curve features, growth charts, family features and light version |
| `forecast_family_chart.py`, `tabular_network.py`, `interval_calibration.py` | family chart with TabPFN v2 and adjustment of the prediction intervals |
| `forecast_light_version.py` | light version and its variants |
| `parametric_laws.py`, `parametric_laws_lm.py` | ten mathematical laws |
| `reference_curve_methods.py` | median gain, nearest curves, ridge regression and boosted trees |
| `pretrained_curve_networks.py`, `context_curve_networks.py` | LC-PFN, Chronos-2, Real-LC-PFN and CTX-LC-PFN |
| `family_chart_analyses.py`, `light_version_analyses.py` | reference data, siblings, components, performance measures and random splits |
| `forecast_by_input.py`, `input_comparison.py`, `model_choice.py` | input of the network and choice of the prediction model |
| `images_texts_*.py`, `within_labels_*.py` | image and text sets, corrupted data, validation within the available labels |
| `collect_forecasts.py`, `main_statistics.py`, `shared_sources.py` | statistics of all comparisons |

In the names of files and options, `pooled` stands for one chart or one model that all algorithms share.

## Parameters

| Method | Parameters |
|---|---|
| Boosted trees of the light version | 300 trees, at most 15 leaves, learning rate 0.04, ridge penalty 5, 80% of the rows and 50% of the columns for each tree, minimum leaf size of N/40 within 5 to 25 rows for a table with N rows, weight 0.5 for rows from half and twice the current size |
| Ridge regression of the light version | penalty from 16 values between 0.1 and 10,000, equally spaced on the logarithmic scale |
| Boosted trees, shared | 300 trees, at most 15 leaves, learning rate 0.04, ridge penalty 5, 80% of the rows and 50% of the columns for each tree, minimum leaf size of 25 rows |
| Boosted trees for single algorithms | 150 trees, at most 7 leaves, learning rate 0.05, minimum leaf size of one quarter of the reference curves within 2 to 5 |
| Ridge regression as a comparison method | penalty from 20 values between 0.1 and 10,000, equally spaced on the logarithmic scale |
| Real-LC-PFN and CTX-LC-PFN | six layers, width 128, 1,500 steps with 64 curves each, learning rate 0.001, beta distributions with log-normal parameters (standard deviation 0.35), shift toward a random level for 30% of the curves |
| Intervals of the family chart | adjustment factors 1.146, 1.232 and 1.329 for the 50%, 80% and 90% intervals |
| Intervals of the single-curve model | adjustment factors 1.127, 1.224 and 1.305 |
| Corrupted data | wrong labels with probability 0.3, examples from another dataset with probability 0.5 and labels equal to the class number modulo the number of classes |

## Arrays

Learning curves have the shape [dataset, algorithm, size, part]. The size index k refers to ceil(16 * 2^(k/8)) examples, and the parts are the training, validation and test errors. Forecasts have the shape [dataset, algorithm, current size, factor], with current sizes of 64, 128, 256, 512, 1,024 and 2,048 labels and factors of 2, 4, 8, 16 and 32.
