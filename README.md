# CS4260 Final Project — Wine Quality Classifier

Predict whether a red wine is high quality from its chemical measurements. The pipeline in `model.py` cleans the [Wine Quality dataset](https://www.kaggle.com/datasets/yasserh/wine-quality-dataset) (`WineQT.csv`), labels wines with quality 7 or higher as high quality, and compares a logistic regression baseline with a random forest.

High-quality wines are uncommon (about 13.5% of the cleaned data), so models are selected and compared with F1 and precision-recall AUC rather than accuracy.

## Project layout

| Path | What it is |
| --- | --- |
| `model.py` | Full pipeline: cleaning, both models, comparison, and plots |
| `results.json` | Cleaning stats, cross-validation scores, test metrics, coefficients, and feature importance |
| `images/logreg_results.png` | Logistic regression confusion matrix and precision-recall curve |
| `images/logreg_coefficients.png` | Standardized logistic regression coefficients |
| `images/rf_feature_importance.png` | Random forest permutation importance |
| `images/model_comparison.png` | Side-by-side test metrics |
| `images/rf_vs_logreg_results.png` | Both confusion matrices and both precision-recall curves |

`model.py` creates `images/` if it is missing and overwrites those PNGs on each run. The dataset is downloaded at runtime and is not stored in the repo.

## How to run

Python 3 with these packages:

```bash
pip install "kagglehub[pandas-datasets]" scikit-learn pandas matplotlib
```

`kagglehub` downloads `WineQT.csv` from Kaggle on the first run. If that download asks you to sign in, create a Kaggle API token and place it at `~/.kaggle/kaggle.json`.

Then, from this directory:

```bash
python model.py
```

The script prints cleaning stats, cross-validation scores, and test metrics, and writes those numbers to `results.json`. Each plot is saved under `images/` and also opened in a window; close the window to continue. The random forest grid search is the slow step (a couple of minutes).

`RANDOM_STATE = 42` fixes the split and both models, so a rerun uses the same folds.

## What the pipeline does

**Cleaning.** Column names are normalized, the row `Id` is dropped, values are coerced to numbers, and rows with missing or physically impossible measurements are removed. Exact duplicate rows are dropped so the same wine cannot appear in both train and test. The binary label is `high_quality = 1` when `quality >= 7`.

The cleaned set has 1,018 wines and 11 features: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, and alcohol. Quality scores run from 3 to 8. 137 wines (13.5%) are high quality. The stratified split keeps that rate in both sets: 814 training rows (13.5% high quality) and 204 test rows (13.2% high quality). A random classifier’s precision-recall AUC on the test set is that 13.2% base rate.

**Logistic regression.** Features are standardized inside a scikit-learn pipeline so the scaler is fit only on each training fold. `GridSearchCV` picks `C` and `class_weight` (`None` vs `balanced`) by 5-fold stratified F1. Coefficients are on the standardized scale, so they can be compared: each one is the change in log-odds of high quality for a one-standard-deviation increase in that feature.

**Random forest.** 300 trees, with a grid over `max_depth`, `min_samples_leaf`, `max_features`, and `class_weight` (`None`, `balanced`, `balanced_subsample`), again selected by the same 5 folds and F1. Trees are not scaled. Feature importance is permutation importance: the drop in test precision-recall AUC when that feature is shuffled.

## Results

Scores below are on the held-out test set, at the default 0.5 decision threshold. Precision-recall AUC uses the predicted probability of high quality.

| Metric | Logistic regression | Random forest |
| --- | ---: | ---: |
| Precision | 0.36 | 0.56 |
| Recall | 0.78 | 0.74 |
| F1 | 0.49 | 0.63 |
| PR-AUC | 0.44 | 0.69 |

The test set has 27 high-quality wines and 177 low-quality wines.

|  | Predicted low | Predicted high |
| --- | ---: | ---: |
| Logistic regression, actually low | 140 | 37 |
| Logistic regression, actually high | 6 | 21 |
| Random forest, actually low | 161 | 16 |
| Random forest, actually high | 7 | 20 |

Both models beat the 0.13 random-guess floor. Logistic regression finds slightly more of the high-quality wines (recall 0.78 vs 0.74) but flags many more ordinary wines as high quality (37 false positives vs 16). The random forest is the stronger model on the metrics that matter here: F1 0.63 vs 0.49, and precision-recall AUC 0.69 vs 0.44. Its precision-recall curve stays above the logistic regression curve across most of the recall range. Those curves and the confusion matrices are in `images/model_comparison.png` and `images/rf_vs_logreg_results.png`.

**What the models use.** Alcohol and sulphates are the strongest signals in both models, and both treat higher alcohol and higher sulphates as evidence of high quality. Volatile acidity is the next most important feature for the forest and a strong negative coefficient for logistic regression (more volatile acidity, lower odds of high quality). Density is the largest negative logistic coefficient. Chlorides, residual sugar, and free sulfur dioxide barely move the forest’s precision-recall AUC when shuffled. The coefficient and importance charts are `images/logreg_coefficients.png` and `images/rf_feature_importance.png`.

Cross-validation means, standard deviations, the chosen hyperparameters, and the class-weight comparison are printed when you run `model.py` and written to `results.json`.
