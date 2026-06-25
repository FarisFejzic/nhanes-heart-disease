import os
import pandas as pd

from src import config
from src.evaluation import (
    compute_metrics,
    plot_roc_curves,
    plot_pr_curves,
    plot_confusion_matrices,
    plot_metrics_comparison,
)

METRIC_COLS = {
    "accuracy":  "Accuracy",
    "precision": "Precision",
    "recall":    "Recall",
    "f1":        "F1",
    "roc_auc":   "ROC-AUC",
    "pr_auc":    "PR-AUC",
}


def reconstruct_tuned_results():
    wide_rows = []   # for the wide CSV (one row per model+dataset)
    long_rows = []   # for plots (need long format)
    missing   = []

    for dataset in config.DATASETS:
        predictions = {}

        for model in config.MODELS:
            pred_path = os.path.join(
                config.PREDICTIONS_DIR,
                f"{dataset}_{model}_tuned.csv"
            )

            if not os.path.exists(pred_path):
                print(f"  missing: {dataset}_{model}_tuned.csv")
                missing.append((dataset, model))
                continue

            df = pd.read_csv(pred_path)
            metrics = compute_metrics(
                df["y_true"].values,
                df["y_pred"].values,
                df["y_proba"].values,
            )

            # wide row — one row per (model, dataset)
            wide_row = {
                "Model":   config.MODEL_LABELS[model],
                "Dataset": config.DATASET_LABELS[dataset],
            }
            for key, col_name in METRIC_COLS.items():
                wide_row[col_name] = round(metrics[key], 4)
            wide_rows.append(wide_row)

            # long rows for plots
            for metric_name, value in metrics.items():
                long_rows.append({
                    "dataset": dataset,
                    "model":   model,
                    "metric":  metric_name,
                    "value":   value,
                })

            predictions[model] = {
                "y_true":  df["y_true"].values,
                "y_pred":  df["y_pred"].values,
                "y_proba": df["y_proba"].values,
            }

            print(f"  loaded: {dataset}_{model}_tuned.csv")

        # plots per dataset
        if predictions:
            plot_roc_curves(dataset, predictions,
                os.path.join(config.PLOTS_DIR, f"{dataset}_roc_tuned.png"))
            plot_pr_curves(dataset, predictions,
                os.path.join(config.PLOTS_DIR, f"{dataset}_pr_tuned.png"))
            plot_confusion_matrices(dataset, predictions,
                os.path.join(config.PLOTS_DIR, f"{dataset}_confusion_tuned.png"))

    if not wide_rows:
        print("\nNo prediction files found. Check results/predictions/")
        return

    # save wide CSV — paste directly into Google Docs
    wide_df = pd.DataFrame(wide_rows)
    wide_path = os.path.join(config.METRICS_DIR, "test_results_tuned.csv")
    wide_df.to_csv(wide_path, index=False)

    # save long CSV for any downstream analysis
    long_df = pd.DataFrame(long_rows)
    long_path = os.path.join(config.METRICS_DIR, "test_results_tuned_long.csv")
    long_df.to_csv(long_path, index=False)

    # metrics comparison plot needs long format
    plot_metrics_comparison(
        long_df,
        os.path.join(config.PLOTS_DIR, "metrics_comparison_tuned.png")
    )

    # print summary
    print(f"\n{'=' * 70}")
    print(f"  TUNED RESULTS — {config.PRIMARY_METRIC}")
    print(f"{'=' * 70}")
    print(wide_df.to_string(index=False))

    if missing:
        print(f"\n  Missing files: {missing}")
    print(f"\n  Saved: {wide_path}")


if __name__ == "__main__":
    reconstruct_tuned_results()