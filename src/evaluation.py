"""
Metrics computation and result plotting for the NHANES harness.

Public functions:
    compute_metrics(y_true, y_pred, y_proba) -> dict
    plot_roc_curves(dataset, predictions, save_path)
    plot_pr_curves(dataset, predictions, save_path)
    plot_confusion_matrices(dataset, predictions, save_path)
    plot_metrics_comparison(metrics_df, save_path)

Where 'predictions' is a dict:
    {model_name: {"y_true": ..., "y_pred": ..., "y_proba": ...}}
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve, confusion_matrix,
)

from src import config

def compute_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_proba),
        "pr_auc":    average_precision_score(y_true, y_proba),
    }


def plot_roc_curves(dataset_name, predictions, save_path):
    """Overlay ROC curves for all models on a single figure."""
    plt.figure(figsize=(8, 6))

    for model_name, preds in predictions.items():
        fpr, tpr, _ = roc_curve(preds["y_true"], preds["y_proba"])
        auc = roc_auc_score(preds["y_true"], preds["y_proba"])
        label = f"{config.MODEL_LABELS.get(model_name, model_name)} (AUC={auc:.3f})"
        plt.plot(fpr, tpr, linewidth=2, label=label)

    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(
        f"ROC Curves — {config.DATASET_LABELS.get(dataset_name, dataset_name)}",
        fontweight="bold",
    )
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pr_curves(dataset_name, predictions, save_path):
    """Overlay Precision-Recall curves for all models on a single figure."""
    plt.figure(figsize=(8, 6))
    baseline = None

    for model_name, preds in predictions.items():
        precision, recall, _ = precision_recall_curve(preds["y_true"], preds["y_proba"])
        ap = average_precision_score(preds["y_true"], preds["y_proba"])
        label = f"{config.MODEL_LABELS.get(model_name, model_name)} (AP={ap:.3f})"
        plt.plot(recall, precision, linewidth=2, label=label)
        # Baseline is the positive class fraction
        if baseline is None:
            baseline = float(preds["y_true"].mean()) if hasattr(preds["y_true"], "mean") \
                       else sum(preds["y_true"]) / len(preds["y_true"])

    plt.axhline(y=baseline, color="k", linestyle="--", linewidth=1,
                label=f"Baseline ({baseline:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(
        f"Precision-Recall Curves — {config.DATASET_LABELS.get(dataset_name, dataset_name)}",
        fontweight="bold",
    )
    plt.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrices(dataset_name, predictions, save_path):
    """Grid of confusion matrices, one subplot per model, all in one figure."""
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(4 * n_models, 4))

    if n_models == 1:
        axes = [axes]  # make iterable when only one model

    for ax, (model_name, preds) in zip(axes, predictions.items()):
        cm = confusion_matrix(preds["y_true"], preds["y_pred"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Healthy", "Sick"],
            yticklabels=["Healthy", "Sick"],
            ax=ax, cbar=False,
        )
        ax.set_title(config.MODEL_LABELS.get(model_name, model_name), fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.suptitle(
        f"Confusion Matrices — {config.DATASET_LABELS.get(dataset_name, dataset_name)}",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_metrics_comparison(metrics_df, save_path):
    datasets = metrics_df["dataset"].unique()
    fig, axes = plt.subplots(
        1, len(datasets),
        figsize=(8 * len(datasets), 5),
        sharey=True,
    )

    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        sub = metrics_df[metrics_df["dataset"] == dataset]
        pivot = sub.pivot(index="metric", columns="model", values="value")
        pivot = pivot.reindex(config.METRICS)  # consistent metric ordering
        pivot.plot(kind="bar", ax=ax, width=0.8)

        ax.set_title(config.DATASET_LABELS.get(dataset, dataset), fontweight="bold")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=45)
        ax.legend(title="Model", fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()