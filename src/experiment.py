
import os
import random
import time

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

from src import config
from src.data import load_dataset, summarize_split
from src.models import build_model
from src.evaluation import (
    compute_metrics,
    plot_roc_curves,
    plot_pr_curves,
    plot_confusion_matrices,
    plot_metrics_comparison,
)

def setup():
    """Set seeds, create output directories, return the CV splitter."""
    np.random.seed(config.SEED)
    random.seed(config.SEED)
    tf.random.set_seed(config.SEED)

    for directory in config.ALL_OUTPUT_DIRS:
        os.makedirs(directory, exist_ok=True)

    # One CV splitter, reused across every model — guarantees identical folds
    cv = StratifiedKFold(
        n_splits=config.N_FOLDS,
        shuffle=True,
        random_state=config.SEED,
    )
    return cv

def run_cv(model_name, X_train, y_train, cv):
    """Run k-fold CV for one model. Returns a list of per-fold metric dicts."""
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_fold_train = X_train.iloc[train_idx]
        X_fold_val   = X_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val   = y_train.iloc[val_idx]

        # Fresh model per fold — no state carries between folds
        model = build_model(model_name, y_train=y_fold_train)
        model.fit(X_fold_train, y_fold_train)

        y_pred  = model.predict(X_fold_val)
        y_proba = model.predict_proba(X_fold_val)[:, 1]

        metrics = compute_metrics(y_fold_val, y_pred, y_proba)
        metrics["fold"] = fold_idx
        fold_metrics.append(metrics)

    return fold_metrics


def run_one_experiment(dataset_name, model_name, X_train, X_test, y_train, y_test, cv):
    """Full pipeline for one (dataset, model) combination."""
    print(f"  → {config.MODEL_LABELS[model_name]:<22}", end="", flush=True)
    t0 = time.perf_counter()

    # 1. Cross-validation on training set
    fold_metrics = run_cv(model_name, X_train, y_train, cv)

    # 2. Final fit on full training set
    final_model = build_model(model_name, y_train=y_train)
    final_model.fit(X_train, y_train)

    # 3. Test set evaluation
    y_pred  = final_model.predict(X_test)
    y_proba = final_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_pred, y_proba)

    elapsed = time.perf_counter() - t0

    # 4. Save trained model
    model_path = os.path.join(config.MODELS_DIR, f"{dataset_name}_{model_name}.joblib")
    joblib.dump(final_model, model_path)

    # 5. Save test predictions for later statistical tests / plots
    pred_path = os.path.join(config.PREDICTIONS_DIR, f"{dataset_name}_{model_name}.csv")
    pd.DataFrame({
        "y_true":  y_test.values if hasattr(y_test, "values") else y_test,
        "y_pred":  y_pred,
        "y_proba": y_proba,
    }).to_csv(pred_path, index=False)

    print(f"  ({elapsed:6.1f}s)   AUC: {test_metrics['roc_auc']:.4f}   F1: {test_metrics['f1']:.4f}")

    return fold_metrics, test_metrics

def append_cv_rows(rows_list, dataset_name, model_name, fold_metrics):
    """Append per-fold metrics to long-format collection."""
    for fold_data in fold_metrics:
        fold = fold_data["fold"]
        for metric_name in config.METRICS:
            rows_list.append({
                "dataset": dataset_name,
                "model":   model_name,
                "fold":    fold,
                "metric":  metric_name,
                "value":   fold_data[metric_name],
            })


def append_test_rows(rows_list, dataset_name, model_name, test_metrics):
    """Append test metrics to long-format collection."""
    for metric_name in config.METRICS:
        rows_list.append({
            "dataset": dataset_name,
            "model":   model_name,
            "metric":  metric_name,
            "value":   test_metrics[metric_name],
        })

def aggregate_and_plot(test_df):
    """Read predictions from disk and generate all comparison plots."""
    for dataset in config.DATASETS:
        predictions = {}
        for model_name in config.MODELS:
            pred_path = os.path.join(config.PREDICTIONS_DIR, f"{dataset}_{model_name}.csv")
            if not os.path.exists(pred_path):
                continue
            df = pd.read_csv(pred_path)
            predictions[model_name] = {
                "y_true":  df["y_true"].values,
                "y_pred":  df["y_pred"].values,
                "y_proba": df["y_proba"].values,
            }

        if not predictions:
            continue

        plot_roc_curves(dataset, predictions,
                        os.path.join(config.PLOTS_DIR, f"{dataset}_roc.png"))
        plot_pr_curves(dataset, predictions,
                       os.path.join(config.PLOTS_DIR, f"{dataset}_pr.png"))
        plot_confusion_matrices(dataset, predictions,
                                os.path.join(config.PLOTS_DIR, f"{dataset}_confusion.png"))

    plot_metrics_comparison(test_df,
                            os.path.join(config.PLOTS_DIR, "metrics_comparison.png"))


def print_summary(test_df):
    """Print a clean comparison table to the console."""
    print(f"\n{'=' * 70}")
    print(f"  FINAL SUMMARY — Primary metric: {config.PRIMARY_METRIC}")
    print(f"{'=' * 70}")

    primary = test_df[test_df["metric"] == config.PRIMARY_METRIC]
    pivot = primary.pivot(index="model", columns="dataset", values="value")
    pivot = pivot.reindex(config.MODELS)  # consistent model order

    print(pivot.round(4).to_string())


def main():
    print("\n" + "=" * 70)
    print("  NHANES HEART DISEASE — MODEL COMPARISON HARNESS")
    print(f"  Datasets : {config.DATASETS}")
    print(f"  Models   : {config.MODELS}")
    print(f"  Seed     : {config.SEED}")
    print(f"  CV folds : {config.N_FOLDS}")
    print("=" * 70)

    start_time = time.perf_counter()
    cv = setup()

    cv_rows   = []
    test_rows = []

    for dataset_name in config.DATASETS:
        X_train, X_test, y_train, y_test = load_dataset(dataset_name)
        summarize_split(dataset_name, X_train, X_test, y_train, y_test)

        print()
        for model_name in config.MODELS:
            try:
                fold_metrics, test_metrics = run_one_experiment(
                    dataset_name, model_name,
                    X_train, X_test, y_train, y_test, cv,
                )
                append_cv_rows(cv_rows, dataset_name, model_name, fold_metrics)
                append_test_rows(test_rows, dataset_name, model_name, test_metrics)
            except Exception as e:
                print(f"\n  ✗ FAILED {model_name} on {dataset_name}: {type(e).__name__}: {e}")
                continue

    # Persist results
    cv_df   = pd.DataFrame(cv_rows)
    test_df = pd.DataFrame(test_rows)
    cv_df.to_csv(os.path.join(config.METRICS_DIR, "cv_results.csv"), index=False)
    test_df.to_csv(os.path.join(config.METRICS_DIR, "test_results.csv"), index=False)

    # Plots and summary
    aggregate_and_plot(test_df)
    print_summary(test_df)

    total_time = time.perf_counter() - start_time
    print(f"\n  Total runtime : {total_time / 60:.1f} minutes")
    print(f"  Results saved : {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()