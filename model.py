"""Wine Tasting Agent - full pipeline

1. Data cleaning: load WineQT.csv, clean it, create the binary label, stratified 80/20 split
2. Baseline model: logistic regression
3. Model 2: random forest
4. Comparison: precision, recall, F1 and PR-AUC on the same CV folds and test set

Run: python model.py
Plots are saved as PNG files in the images folder and also shown in a window
(close each one to continue). Numeric results are saved to results.json.
"""


# pip install kagglehub[pandas-datasets] scikit-learn pandas matplotlib

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    precision_score, recall_score, f1_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay, PrecisionRecallDisplay,
)

RANDOM_STATE = 42          # fixed seed so both teammates get the same split
QUALITY_CUTOFF = 7         # quality >= 7 -> high quality (1)
IMAGES_DIR = Path("images")
IMAGES_DIR.mkdir(exist_ok=True)
RESULTS_PATH = Path("results.json")


def json_value(value):
    """Turn numpy and pandas scalars into values json.dumps can write."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return None if np.isnan(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def records_from_frame(frame):
    return [
        {key: json_value(val) for key, val in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def metric_summary(scores):
    return {"mean": float(scores.mean()), "std": float(scores.std())}


def save_results(payload):
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {RESULTS_PATH}")


# ===============================================================
# PART 1 - DATA CLEANING
# ===============================================================


# ---------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------
df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "yasserh/wine-quality-dataset",
    "WineQT.csv",
)
n_loaded_rows, n_loaded_cols = df.shape
print(f"Loaded: {n_loaded_rows} rows, {n_loaded_cols} columns")


# ---------------------------------------------------------------
# 2. Tidy column names: "fixed acidity" -> "fixed_acidity"
# ---------------------------------------------------------------
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# ---------------------------------------------------------------
# 3. Drop the Id column
#    It is just a row number, not a property of the wine. Left in,
#    a model could learn from it, and it hides duplicate rows.
# ---------------------------------------------------------------
df = df.drop(columns=["id"], errors="ignore")

FEATURES = [
    "fixed_acidity", "volatile_acidity", "citric_acid", "residual_sugar",
    "chlorides", "free_sulfur_dioxide", "total_sulfur_dioxide", "density",
    "ph", "sulphates", "alcohol",
]
assert set(FEATURES + ["quality"]) == set(df.columns), df.columns.tolist()

# ---------------------------------------------------------------
# 4. Data types and missing values
# ---------------------------------------------------------------
df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
df["quality"] = pd.to_numeric(df["quality"], errors="coerce")

missing = df.isna().sum()
print("\nMissing values per column:")
print(missing[missing > 0] if missing.any() else " none")
df = df.dropna()

# ---------------------------------------------------------------
# 5. Sanity checks: values that are physically impossible
#    (all measurements should be non-negative, pH between 0 and 14,
#    quality between 0 and 10)
# ---------------------------------------------------------------
bad = (
    (df[FEATURES] < 0).any(axis=1)
    | ~df["ph"].between(0, 14)
    | ~df["quality"].between(0, 10)
)
n_impossible = int(bad.sum())
print(f"\nRows with impossible values: {n_impossible}")
df = df[~bad]

# ---------------------------------------------------------------
# 6. Remove exact duplicate rows
#    The same wine appearing in both train and test would let the
#    model "remember" answers and inflate test scores.
# ---------------------------------------------------------------
n_dupes = df.duplicated().sum()
print(f"Exact duplicate rows removed: {n_dupes}")
df = df.drop_duplicates().reset_index(drop=True)

# ---------------------------------------------------------------
# 7. Binary label: 1 = high quality (>= 7), 0 = low quality (<= 6)
# ---------------------------------------------------------------
df["high_quality"] = (df["quality"] >= QUALITY_CUTOFF).astype(int)

print(f"\nClean dataset: {len(df)} rows")
print("\nQuality score counts:")
print(df["quality"].value_counts().sort_index())
print("\nClass balance (high_quality):")
print(df["high_quality"].value_counts())
print(f"Share high quality: {df['high_quality'].mean():.1%}")


# ---------------------------------------------------------------
# 8. Stratified 80/20 split
#    "Stratified" keeps the same share of high-quality wines in
#    both sets, which matters because they are the rare class.
#    Note: scaling is NOT done here. The StandardScaler is fit on the
#    training set only (inside a Pipeline) to avoid leakage.
# ---------------------------------------------------------------
X = df[FEATURES]
y = df["high_quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

print(f"\nTrain: {len(X_train)} rows, {y_train.mean():.1%} high quality")
print(f"Test: {len(X_test)} rows, {y_test.mean():.1%} high quality")


# ---------------------------------------------------------------
# 9. Save copies of the clean data and the split (optional - the rest
#    of this notebook keeps working from the variables above)
# ---------------------------------------------------------------
df.to_csv("wine_clean.csv", index=False)
X_train.assign(high_quality=y_train).to_csv("wine_train.csv", index=False)
X_test.assign(high_quality=y_test).to_csv("wine_test.csv", index=False)
print("\nSaved wine_clean.csv, wine_train.csv, wine_test.csv")

quality_counts = df["quality"].value_counts().sort_index()
class_counts = df["high_quality"].value_counts()
missing_counts = missing[missing > 0]
results = {
    "data": {
        "loaded_rows": int(n_loaded_rows),
        "loaded_columns": int(n_loaded_cols),
        "missing_values": {str(col): int(count) for col, count in missing_counts.items()},
        "impossible_rows": n_impossible,
        "duplicate_rows_removed": int(n_dupes),
        "clean_rows": int(len(df)),
        "quality_counts": {str(int(score)): int(count) for score, count in quality_counts.items()},
        "class_counts": {"0": int(class_counts.get(0, 0)), "1": int(class_counts.get(1, 0))},
        "share_high_quality": float(df["high_quality"].mean()),
        "train_rows": int(len(X_train)),
        "train_share_high_quality": float(y_train.mean()),
        "test_rows": int(len(X_test)),
        "test_share_high_quality": float(y_test.mean()),
    }
}

# The same 5 folds are used for both models, so their CV scores are directly comparable
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ===============================================================
# PART 2 - BASELINE MODEL: LOGISTIC REGRESSION
# ===============================================================


# ---------------------------------------------------------------
# 1. Pipeline: scale features, then logistic regression
#    The scaler sits inside the pipeline so that during cross-validation
#    it is fit only on the training folds (no peeking at validation data).
# ---------------------------------------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
])


# ---------------------------------------------------------------
# 2. Hyperparameters to try
#    C: regularization strength (smaller C = simpler model)
#    class_weight: None (default) vs "balanced" (mistakes on the rare
#    high-quality class cost more) - the comparison from the proposal
# ---------------------------------------------------------------
param_grid = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}

search = GridSearchCV(
    pipe, param_grid, cv=cv,
    scoring="f1",           # pick the setting with the best F1, per the proposal
    n_jobs=-1,
)
search.fit(X_train, y_train)

print("\nBest settings:", search.best_params_)
print(f"Best CV F1: {search.best_score_:.3f}")

# Default vs balanced, each at its best C, so you can report the comparison
res = pd.DataFrame(search.cv_results_)
res["class_weight"] = res["param_model__class_weight"].fillna("none (default)").astype(str)
best_per_weight = res.loc[res.groupby("class_weight")["mean_test_score"].idxmax()]
print("\nBest CV F1 by class weighting:")
print(best_per_weight[["class_weight", "param_model__C", "mean_test_score", "std_test_score"]]
      .rename(columns={"param_model__C": "C", "mean_test_score": "F1 mean",
                       "std_test_score": "F1 std"})
      .to_string(index=False))


# ---------------------------------------------------------------
# 3. Cross-validation spread for the chosen model (mean +/- std)
#    This is the "normal variation" the random forest must beat.
# ---------------------------------------------------------------
best_model = search.best_estimator_
cv_scores = cross_validate(
    best_model, X_train, y_train, cv=cv,
    scoring=["precision", "recall", "f1", "average_precision"],
)
print("\nCross-validation (5 folds), mean +/- std:")
for m in ["precision", "recall", "f1", "average_precision"]:
    s = cv_scores[f"test_{m}"]
    name = "PR-AUC" if m == "average_precision" else m
    print(f" {name:<10} {s.mean():.3f} +/- {s.std():.3f}")


# ---------------------------------------------------------------
# 4. Final evaluation on the held-out test set (done once)
#    GridSearchCV has already refit the best model on all training data.
# ---------------------------------------------------------------
y_pred = best_model.predict(X_test)                 # 0.5 threshold
y_prob = best_model.predict_proba(X_test)[:, 1]     # probability of high quality

test_results = {
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred),
    "pr_auc": average_precision_score(y_test, y_prob),
}
print("\nTest set results:")
for k, v in test_results.items():
    print(f" {k:<10} {v:.3f}")
print(f" (random-guess PR-AUC floor = {y_test.mean():.3f})")


# ---------------------------------------------------------------
# 5. Plots: confusion matrix and precision-recall curve
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ConfusionMatrixDisplay(
    confusion_matrix(y_test, y_pred), display_labels=["Low", "High"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Logistic regression - confusion matrix")

PrecisionRecallDisplay.from_predictions(
    y_test, y_prob, name="Logistic regression", ax=axes[1]
)
axes[1].axhline(y_test.mean(), linestyle="--", color="gray", label="Random guess")
axes[1].set_title("Precision-recall curve (test set)")
axes[1].legend()

plt.tight_layout()
plt.savefig(IMAGES_DIR / "logreg_results.png", dpi=150)
plt.show()


# ---------------------------------------------------------------
# 6. Coefficients: which features push a wine toward high quality
#    Features were standardized, so sizes are comparable: a coefficient
#    is the change in log-odds for a one-standard-deviation increase.
# ---------------------------------------------------------------
coefs = pd.Series(
    best_model.named_steps["model"].coef_[0], index=X_train.columns
).sort_values()
print("\nCoefficients (standardized):")
print(coefs.round(3).to_string())

logreg_by_weight = best_per_weight[
    ["class_weight", "param_model__C", "mean_test_score", "std_test_score"]
].rename(columns={
    "param_model__C": "C",
    "mean_test_score": "f1_mean",
    "std_test_score": "f1_std",
})
results["logistic_regression"] = {
    "best_settings": {key: json_value(val) for key, val in search.best_params_.items()},
    "best_cv_f1": float(search.best_score_),
    "best_cv_f1_by_class_weight": records_from_frame(logreg_by_weight),
    "cross_validation": {
        ("pr_auc" if metric == "average_precision" else metric): metric_summary(cv_scores[f"test_{metric}"])
        for metric in ["precision", "recall", "f1", "average_precision"]
    },
    "test": {key: float(val) for key, val in test_results.items()},
    "random_guess_pr_auc_floor": float(y_test.mean()),
    "coefficients": {feature: float(value) for feature, value in coefs.items()},
}

coefs.plot.barh(figsize=(7, 5), color=np.where(coefs > 0, "tab:green", "tab:red"))
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Logistic regression coefficients")
plt.xlabel("Effect on log-odds of high quality (per 1 std)")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "logreg_coefficients.png", dpi=150)
plt.show()


# ===============================================================
# PART 3 - RANDOM FOREST
# ===============================================================


# ---------------------------------------------------------------
# 1. Random forest + hyperparameter search
#    No scaler: trees split on thresholds, so feature scale does not matter.
#    max_depth / min_samples_leaf: limit how deep trees grow (overfitting control)
#    max_features: how many features each split may consider (tree diversity)
#    class_weight: None vs "balanced" vs "balanced_subsample" (balanced per
#    bootstrap sample) - the same class-weighting comparison as the baseline
#    Takes about 2 minutes on Colab.
# ---------------------------------------------------------------
rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)

rf_param_grid = {
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced", "balanced_subsample"],
}

rf_search = GridSearchCV(
    rf, rf_param_grid, cv=cv,
    scoring="f1",           # same selection rule as the baseline
    n_jobs=-1,
)
rf_search.fit(X_train, y_train)

print("Best settings:", rf_search.best_params_)
print(f"Best CV F1: {rf_search.best_score_:.3f}")

rf_res = pd.DataFrame(rf_search.cv_results_)
rf_res["class_weight"] = rf_res["param_class_weight"].fillna("none (default)").astype(str)
rf_best_per_weight = rf_res.loc[rf_res.groupby("class_weight")["mean_test_score"].idxmax()]
print("\nBest CV F1 by class weighting:")
print(rf_best_per_weight[["class_weight", "param_max_depth", "param_min_samples_leaf",
                          "param_max_features", "mean_test_score", "std_test_score"]]
      .rename(columns={"param_max_depth": "max_depth", "param_min_samples_leaf": "min_leaf",
                       "param_max_features": "max_feat", "mean_test_score": "F1 mean",
                       "std_test_score": "F1 std"})
      .to_string(index=False))

rf_best = rf_search.best_estimator_   # already refit on all training data


# ---------------------------------------------------------------
# 2. Feature importance
#    Permutation importance: how much PR-AUC drops on the test set when one
#    feature's values are shuffled. Unlike the built-in impurity importance it
#    is not biased toward features with many distinct values, and it can be
#    compared with the logistic regression coefficients above.
# ---------------------------------------------------------------
perm = permutation_importance(
    rf_best, X_test, y_test, scoring="average_precision",
    n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1,
)
imp = pd.DataFrame({
    "permutation (PR-AUC drop)": perm.importances_mean,
    "permutation std": perm.importances_std,
    "impurity": rf_best.feature_importances_,
}, index=X_train.columns).sort_values("permutation (PR-AUC drop)")
print(imp.round(3).to_string())

rf_by_weight = rf_best_per_weight[
    ["class_weight", "param_max_depth", "param_min_samples_leaf",
     "param_max_features", "mean_test_score", "std_test_score"]
].rename(columns={
    "param_max_depth": "max_depth",
    "param_min_samples_leaf": "min_samples_leaf",
    "param_max_features": "max_features",
    "mean_test_score": "f1_mean",
    "std_test_score": "f1_std",
})
results["random_forest"] = {
    "best_settings": {key: json_value(val) for key, val in rf_search.best_params_.items()},
    "best_cv_f1": float(rf_search.best_score_),
    "best_cv_f1_by_class_weight": records_from_frame(rf_by_weight),
    "feature_importance": [
        {
            "feature": feature,
            "permutation_pr_auc_drop": float(row["permutation (PR-AUC drop)"]),
            "permutation_std": float(row["permutation std"]),
            "impurity": float(row["impurity"]),
        }
        for feature, row in imp.iterrows()
    ],
}

imp["permutation (PR-AUC drop)"].plot.barh(
    xerr=imp["permutation std"], figsize=(7, 5), color="tab:orange")
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Random forest - permutation importance (test set)")
plt.xlabel("Drop in PR-AUC when feature is shuffled")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "rf_feature_importance.png", dpi=150)
plt.show()


# ===============================================================
# PART 4 - COMPARISON: LOGISTIC REGRESSION VS. RANDOM FOREST
# ===============================================================


# ---------------------------------------------------------------
# 1. Cross-validation: mean +/- std on the same 5 folds
# ---------------------------------------------------------------
METRICS = ["precision", "recall", "f1", "average_precision"]   # average_precision = PR-AUC
models = {"Logistic regression": best_model, "Random forest": rf_best}

all_cv = {name: cross_validate(m, X_train, y_train, cv=cv, scoring=METRICS)
          for name, m in models.items()}

rows = []
for name, s in all_cv.items():
    rows.append({"model": name, **{
        ("pr_auc" if m == "average_precision" else m):
            f"{s[f'test_{m}'].mean():.3f} +/- {s[f'test_{m}'].std():.3f}"
        for m in METRICS}})
cv_table = pd.DataFrame(rows).set_index("model")
print("Cross-validation (5 folds), mean +/- std:")
print(cv_table.to_string())

# Paired comparison: same folds, so compare fold by fold.
# A difference smaller than the fold-to-fold spread is not a real win.
print("\nRandom forest minus logistic regression, per fold:")
for m in METRICS:
    d = all_cv["Random forest"][f"test_{m}"] - all_cv["Logistic regression"][f"test_{m}"]
    name = "pr_auc" if m == "average_precision" else m
    print(f" {name:<10} mean diff {d.mean():+.3f} (std {d.std():.3f}), "
          f"RF better in {(d > 0).sum()}/5 folds")


# ---------------------------------------------------------------
# 2. Test set: both models, done once
# ---------------------------------------------------------------
test_rows, preds = {}, {}
for name, m in models.items():
    pred = m.predict(X_test)                # 0.5 threshold
    prob = m.predict_proba(X_test)[:, 1]    # probability of high quality
    preds[name] = (pred, prob)
    test_rows[name] = {
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "pr_auc": average_precision_score(y_test, prob),
    }

test_table = pd.DataFrame(test_rows).T
test_table.loc["Difference (RF - LR)"] = (
    test_table.loc["Random forest"] - test_table.loc["Logistic regression"])
print("Test set results:")
print(test_table.round(3).to_string())
print(f"(random-guess PR-AUC floor = {y_test.mean():.3f})")

fold_diff = {}
for metric in METRICS:
    diff = all_cv["Random forest"][f"test_{metric}"] - all_cv["Logistic regression"][f"test_{metric}"]
    key = "pr_auc" if metric == "average_precision" else metric
    fold_diff[key] = {
        "mean_diff": float(diff.mean()),
        "std": float(diff.std()),
        "rf_better_folds": int((diff > 0).sum()),
        "n_folds": int(len(diff)),
    }

results["comparison"] = {
    "cross_validation": {
        name: {
            ("pr_auc" if metric == "average_precision" else metric): metric_summary(scores[f"test_{metric}"])
            for metric in METRICS
        }
        for name, scores in all_cv.items()
    },
    "random_forest_minus_logistic_regression": fold_diff,
    "test": {
        name: {metric: float(test_table.loc[name, metric]) for metric in test_table.columns}
        for name in test_table.index
    },
    "random_guess_pr_auc_floor": float(y_test.mean()),
}
save_results(results)


# ---------------------------------------------------------------
# 3. Side-by-side bar chart of the four metrics (test set)
# ---------------------------------------------------------------
ax = test_table.loc[["Logistic regression", "Random forest"]].T.plot.bar(
    figsize=(8, 4.5), rot=0, color=["tab:blue", "tab:orange"])
ax.axhline(y_test.mean(), linestyle="--", color="gray", linewidth=1, label="PR-AUC random floor")
ax.set_ylim(0, 1)
ax.set_ylabel("Score (test set)")
ax.set_title("Logistic regression vs. random forest")
for c in ax.containers:
    ax.bar_label(c, fmt="%.2f", fontsize=8)
ax.legend()
plt.tight_layout()
plt.savefig(IMAGES_DIR / "model_comparison.png", dpi=150)
plt.show()


# ---------------------------------------------------------------
# 4. Confusion matrices and precision-recall curves, both models
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

for ax, (name, (pred, _)) in zip(axes[:2], preds.items()):
    ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred), display_labels=["Low", "High"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} - confusion matrix")

for name, (_, prob) in preds.items():
    PrecisionRecallDisplay.from_predictions(y_test, prob, name=name, ax=axes[2])
axes[2].axhline(y_test.mean(), linestyle="--", color="gray", label="Random guess")
axes[2].set_title("Precision-recall curves (test set)")
axes[2].legend()

plt.tight_layout()
plt.savefig(IMAGES_DIR / "rf_vs_logreg_results.png", dpi=150)
plt.show()