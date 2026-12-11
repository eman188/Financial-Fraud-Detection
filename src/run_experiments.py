"""Run the reproducible, holdout-safe fraud detection experiments.

Usage: python -m src.run_experiments --data data/training.csv
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.fraud_detection import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    engineer_features,
    make_preprocessor,
    predict_knn_from_scratch,
    prepare_features,
)

SEED = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
FALSE_POSITIVE_COST = 1.0
FALSE_NEGATIVE_COST = 10.0
OUTPUT_DIR = Path("reports")
MODEL_PATH = Path("models/final_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")


def make_pipeline(
    classifier, *, scale_numeric: bool = True, dense: bool = False, features=None
):
    return Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(
                    scale_numeric=scale_numeric, dense=dense, features=features
                ),
            ),
            ("classifier", classifier),
        ]
    )


def metric_row(y_true, scores, threshold: float) -> dict:
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def choose_cost_threshold(y_true, scores) -> tuple[float, list[dict]]:
    """Choose among a preregistered grid using validation data only."""
    rows = []
    for threshold in np.arange(0.05, 1.00, 0.05):
        row = metric_row(y_true, scores, float(round(threshold, 2)))
        row["estimated_cost"] = (
            FALSE_POSITIVE_COST * row["fp"]
            + FALSE_NEGATIVE_COST * row["fn"]
        )
        rows.append(row)
    best = min(rows, key=lambda row: (row["estimated_cost"], -row["recall"], -row["threshold"]))
    return float(best["threshold"]), rows


def stratified_sample(X, y, n: int, seed: int = SEED):
    if len(X) <= n:
        return X.copy(), y.copy()
    sampled_X, _, sampled_y, _ = train_test_split(
        X,
        y,
        train_size=n,
        random_state=seed,
        stratify=y,
    )
    return sampled_X, sampled_y


def fit_and_score(name, estimator, X_train, y_train, X_valid, y_valid, *, threshold=0.5):
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    scores = estimator.predict_proba(X_valid)[:, 1]
    row = {"model": name, **metric_row(y_valid, scores, threshold)}
    row["fit_seconds"] = round(time.perf_counter() - start, 2)
    return estimator, row, scores


def model_factories(features):
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=600,
                solver="liblinear",
                random_state=SEED,
            ),
            features=features,
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=SEED,
            ),
            scale_numeric=False,
            features=features,
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=120,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            scale_numeric=False,
            features=features,
        ),
        "K-Nearest Neighbors": make_pipeline(
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
            dense=True,
            features=features,
        ),
        "Gaussian Naive Bayes": make_pipeline(
            GaussianNB(), dense=True, features=features
        ),
    }


def select_feature_sets(feature_importance: dict[str, float]):
    """Keep the ranked top eight for comparison and all inputs for final training."""
    selected_subset = list(feature_importance)[:8]
    final_features = list(FEATURE_COLUMNS)
    return selected_subset, final_features


def calculate_feature_importance(X_train, y_train) -> dict[str, float]:
    """Aggregate RF impurity importance back to the 12 raw input features."""
    pipeline = make_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        scale_numeric=False,
    )
    pipeline.fit(X_train, y_train)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    values = pipeline.named_steps["classifier"].feature_importances_
    totals = {feature: 0.0 for feature in FEATURE_COLUMNS}
    for transformed_name, value in zip(names, values):
        raw_name = transformed_name.split("__", maxsplit=1)[-1]
        # One-hot names begin with the raw categorical column and an underscore.
        candidates = [
            feature for feature in CATEGORICAL_FEATURES
            if raw_name == feature or raw_name.startswith(feature + "_")
        ]
        feature = candidates[0] if candidates else raw_name
        if feature in totals:
            totals[feature] += float(value)
    return dict(sorted(totals.items(), key=lambda item: item[1], reverse=True))


def write_plots(model_rows, test_metrics, robustness_rows, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(model_rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(frame["model"], frame["average_precision"], color="#2b6cb0")
    axes[0].invert_yaxis()
    axes[0].set_title("Validation Average Precision")
    axes[0].set_xlabel("Average precision")
    axes[1].barh(frame["model"], frame["f1"], color="#2f855a")
    axes[1].invert_yaxis()
    axes[1].set_title("Validation F1 at 0.50")
    axes[1].set_xlabel("F1 score")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    matrix = np.array([[test_metrics["tn"], test_metrics["fp"]], [test_metrics["fn"], test_metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted normal", "Predicted fraud"])
    ax.set_yticks([0, 1], labels=["Actual normal", "Actual fraud"])
    ax.set_title("Untouched Holdout Confusion Matrix")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, label="Transactions")
    fig.tight_layout()
    fig.savefig(figures_dir / "holdout_confusion_matrix.png", dpi=160)
    plt.close(fig)

    robustness = pd.DataFrame(robustness_rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(robustness["condition"], robustness["average_precision"], color="#805ad5")
    ax.set_ylabel("Average precision")
    ax.set_title("Validation Robustness Checks (fixed threshold only affects F1)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figures_dir / "robustness.png", dpi=160)
    plt.close(fig)


def run(data_path: Path) -> dict:
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(data_path)
    X, y = prepare_features(raw)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    X_fit, X_valid, y_fit, y_valid = train_test_split(
        X_dev,
        y_dev,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=y_dev,
    )

    results: dict = {
        "dataset": {
            "rows": int(len(raw)),
            "raw_columns": int(raw.shape[1]),
            "input_features": int(X.shape[1]),
            "fraud_cases": int(y.sum()),
            "fraud_rate": float(y.mean()),
            "seed": SEED,
            "split": "stratified 64% fit / 16% validation / 20% holdout",
        },
        "class_counts": {
            "fit": {str(k): int(v) for k, v in y_fit.value_counts().sort_index().items()},
            "validation": {str(k): int(v) for k, v in y_valid.value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
    }

    # All feature rankings are computed on the fit partition, never on validation/test.
    feature_importance = calculate_feature_importance(X_fit, y_fit)
    selected_features, final_features = select_feature_sets(feature_importance)
    results["feature_importance"] = feature_importance
    results["selected_features"] = selected_features
    results["final_features"] = final_features
    results["final_model_feature_count"] = len(final_features)
    results["holdout_note"] = (
        "The 20% holdout was previously evaluated for the 8-feature finalist. "
        "The revised 12-feature score is reported transparently but is not a pristine independent test."
    )

    # Compare all 12 engineered input features with the fit-only top-8 subset.
    full_rf, full_row, _ = fit_and_score(
        "RF (all 12 features)",
        make_pipeline(
            RandomForestClassifier(
                n_estimators=120,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            scale_numeric=False,
        ),
        X_fit,
        y_fit,
        X_valid,
        y_valid,
    )
    selected_rf, selected_rf_row, _ = fit_and_score(
        "RF (selected 8 features)",
        make_pipeline(
            RandomForestClassifier(
                n_estimators=120,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            scale_numeric=False,
            features=selected_features,
        ),
        X_fit[selected_features],
        y_fit,
        X_valid[selected_features],
        y_valid,
    )
    results["feature_subset_comparison"] = [full_row, selected_rf_row]

    # Baseline and five required classifiers are compared on validation only.
    comparison_rows = []
    baseline, baseline_row, _ = fit_and_score(
        "Dummy (prior baseline)",
        make_pipeline(DummyClassifier(strategy="prior"), features=final_features),
        X_fit[final_features],
        y_fit,
        X_valid[final_features],
        y_valid,
    )
    comparison_rows.append(baseline_row)

    fitted_models = {}
    model_inputs = {"Logistic Regression": (X_fit, X_valid)}
    for name, estimator in model_factories(final_features).items():
        estimator = clone(estimator)
        train_part = X_fit[final_features]
        valid_part = X_valid[final_features]
        if name == "K-Nearest Neighbors":
            train_part, y_part = stratified_sample(train_part, y_fit, 12000)
        else:
            y_part = y_fit
        fitted, row, _ = fit_and_score(
            name, estimator, train_part, y_part, valid_part, y_valid
        )
        row["training_rows"] = int(len(train_part))
        comparison_rows.append(row)
        fitted_models[name] = fitted
    results["model_comparison"] = comparison_rows

    # Under/overfitting demonstration using the same train/validation partitions.
    overfit_rows = []
    for label, depth in [("Shallow tree (depth=1)", 1), ("Regularized tree (depth=5)", 5), ("Unrestricted tree", None)]:
        estimator = make_pipeline(
            DecisionTreeClassifier(
                max_depth=depth,
                class_weight="balanced",
                random_state=SEED,
            ),
            scale_numeric=False,
            features=final_features,
        )
        estimator.fit(X_fit[final_features], y_fit)
        train_pred = estimator.predict(X_fit[final_features])
        valid_pred = estimator.predict(X_valid[final_features])
        overfit_rows.append(
            {
                "model": label,
                "max_depth": depth,
                "train_f1": float(f1_score(y_fit, train_pred, zero_division=0)),
                "validation_f1": float(f1_score(y_valid, valid_pred, zero_division=0)),
            }
        )
    results["fit_complexity"] = overfit_rows

    # Hyperparameter selection is confined to the fit partition and uses stratified CV.
    tuning_pipeline = make_pipeline(
        RandomForestClassifier(
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        scale_numeric=False,
        features=final_features,
    )
    parameter_space = {
        "classifier__n_estimators": [100, 150],
        "classifier__max_depth": [None, 20, 30],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.5],
    }
    search = RandomizedSearchCV(
        tuning_pipeline,
        parameter_space,
        n_iter=4,
        scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
        random_state=SEED,
        n_jobs=1,
        refit=True,
        verbose=1,
    )
    start = time.perf_counter()
    search.fit(X_fit[final_features], y_fit)
    results["tuning"] = {
        "best_params": search.best_params_,
        "best_cv_average_precision": float(search.best_score_),
        "cv_folds": 3,
        "candidates": 4,
        "seconds": round(time.perf_counter() - start, 2),
    }
    tuned_model = search.best_estimator_
    validation_scores = tuned_model.predict_proba(X_valid[final_features])[:, 1]
    threshold, threshold_rows = choose_cost_threshold(y_valid, validation_scores)
    results["threshold_selection"] = {
        "threshold": threshold,
        "false_positive_cost": FALSE_POSITIVE_COST,
        "false_negative_cost": FALSE_NEGATIVE_COST,
        "validation_metrics": metric_row(y_valid, validation_scores, threshold),
        "grid_results": threshold_rows,
    }

    # Scaling controlled experiment: a stratified subsample keeps KNN feasible.
    raw_knn_X, raw_knn_y = stratified_sample(X_fit[final_features], y_fit, 8000, SEED)
    raw_knn_valid_X, raw_knn_valid_y = stratified_sample(X_valid[final_features], y_valid, 5000, SEED + 1)
    scale_rows = []
    for label, scaled in [("Raw numeric scale", False), ("Robust-scaled numeric", True)]:
        estimator = make_pipeline(
            KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
            scale_numeric=scaled,
            dense=True,
            features=final_features,
        )
        estimator.fit(raw_knn_X, raw_knn_y)
        scores = estimator.predict_proba(raw_knn_valid_X)[:, 1]
        row = {"condition": label, **metric_row(raw_knn_valid_y, scores, 0.5)}
        row["training_rows"] = int(len(raw_knn_X))
        row["validation_rows"] = int(len(raw_knn_valid_X))
        scale_rows.append(row)
    results["knn_scaling"] = scale_rows

    # Scratch KNN correctness: compare labels to sklearn on exactly the same arrays.
    scratch_train_X, scratch_train_y = stratified_sample(X_fit[final_features], y_fit, 300, SEED + 2)
    scratch_valid_X, scratch_valid_y = stratified_sample(X_valid[final_features], y_valid, 100, SEED + 3)
    scratch_preprocessor = make_preprocessor(
        scale_numeric=True, dense=True, features=final_features
    )
    scratch_train_matrix = scratch_preprocessor.fit_transform(scratch_train_X)
    scratch_valid_matrix = scratch_preprocessor.transform(scratch_valid_X)
    scratch_reference = KNeighborsClassifier(n_neighbors=5, weights="uniform")
    scratch_reference.fit(scratch_train_matrix, scratch_train_y)
    scratch_expected = scratch_reference.predict(scratch_valid_matrix)
    scratch_actual = predict_knn_from_scratch(
        scratch_train_matrix, scratch_train_y, scratch_valid_matrix, k=5
    )
    results["scratch_knn_verification"] = {
        "train_rows": int(len(scratch_train_y)),
        "validation_rows": int(len(scratch_valid_y)),
        "k": 5,
        "prediction_match_rate": float(np.mean(scratch_actual == scratch_expected)),
        "same_inputs_and_preprocessing": True,
    }

    # Robustness tests alter copies of validation inputs. The fitted model and
    # threshold are kept fixed; these are stress tests, not model-selection data.
    robustness_rows = []
    rng = np.random.default_rng(SEED)
    missing_copy = X_valid[final_features].copy()
    missing_mask = rng.random(missing_copy.shape) < 0.10
    missing_copy = missing_copy.mask(missing_mask)
    noisy_copy = X_valid[final_features].copy()
    for feature in NUMERIC_FEATURES:
        if feature in noisy_copy:
            spread = float(X_fit[feature].std())
            noisy_copy[feature] = noisy_copy[feature] + rng.normal(0, 0.10 * spread, len(noisy_copy))
    shifted_copy = X_valid[final_features].copy()
    for feature in ("Amount", "Value"):
        if feature in shifted_copy:
            shifted_copy[feature] = shifted_copy[feature] * 1.5
    for condition, altered in [
        ("Clean validation", X_valid[final_features]),
        ("10% missing values", missing_copy),
        ("10%-SD numeric noise", noisy_copy),
        ("Amount and Value ×1.5", shifted_copy),
    ]:
        scores = tuned_model.predict_proba(altered)[:, 1]
        robustness_rows.append(
            {"condition": condition, **metric_row(y_valid, scores, threshold)}
        )
    results["robustness"] = robustness_rows

    # Refit the 12-feature finalist on fit + validation. The holdout was
    # previously reported for the 8-feature candidate, so this estimate is
    # disclosed as a repeat evaluation rather than a pristine independent test.
    X_refit = pd.concat([X_fit, X_valid], axis=0)
    y_refit = pd.concat([y_fit, y_valid], axis=0)
    final_model = clone(tuned_model)
    final_model.fit(X_refit[final_features], y_refit)
    test_scores = final_model.predict_proba(X_test[final_features])[:, 1]
    test_metrics = metric_row(y_test, test_scores, threshold)
    results["holdout_evaluation"] = test_metrics
    results["test_evaluations"] = 2


    # Save the deployable model locally only; training data/model binaries stay out of Git.
    joblib.dump(final_model, MODEL_PATH)
    metadata = {
        "threshold": threshold,
        "features": final_features,
        "target": TARGET_COLUMN,
        "score_semantics": "uncalibrated ranking score; not a reliable probability",
        "seed": SEED,
        "false_positive_cost": FALSE_POSITIVE_COST,
        "false_negative_cost": FALSE_NEGATIVE_COST,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    results["model_artifact"] = str(MODEL_PATH.as_posix())
    results["model_metadata"] = metadata

    results_path = OUTPUT_DIR / "experiment_results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(OUTPUT_DIR / "threshold_grid.csv", index=False)
    pd.DataFrame(robustness_rows).to_csv(OUTPUT_DIR / "robustness.csv", index=False)
    write_plots(comparison_rows, test_metrics, robustness_rows, OUTPUT_DIR / "figures")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/training.csv"))
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(
            f"Dataset not found: {args.data}. Obtain the licensed Xente data from "
            "the official source; do not publish or redistribute it."
        )
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        output = run(args.data)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
