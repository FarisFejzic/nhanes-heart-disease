import os
import numpy as np
import pandas as pd

from src import config
from src.evaluation import compute_metrics


# what to optimize for: "f1", "f2", or "recall_floor"
OBJECTIVE    = "f1"
RECALL_FLOOR = 0.80   

# threshold candidates
THRESHOLDS = np.arange(0.05, 0.96, 0.01)


def find_best_threshold(y_true, y_proba, objective, recall_floor):
    best_thr = 0.5
    best_score = -1.0

    for thr in THRESHOLDS:
        y_pred = (y_proba >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)

        if objective == "f1":
            score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        elif objective == "f2":
            denom = (4 * precision) + recall
            score = (5 * precision * recall / denom) if denom > 0 else 0.0

        elif objective == "recall_floor":
            if recall < recall_floor:
                continue
            score = precision  # maximize precision subject to recall >= floor

        else:
            raise ValueError(f"Unknown objective: {objective}")

        if score > best_score:
            best_score = score
            best_thr   = thr

    return best_thr, best_score


def tune_thresholds():
    rows = []

    print(f"  Objective: {OBJECTIVE}" + (f" (recall floor {RECALL_FLOOR})" if OBJECTIVE == "recall_floor" else ""))
    print()

    for dataset in config.DATASETS:
        for model in config.MODELS:
            pred_path = os.path.join(
                config.PREDICTIONS_DIR,
                f"{dataset}_{model}_tuned.csv"
            )

            if not os.path.exists(pred_path):
                print(f"  missing: {dataset}_{model}_tuned.csv")
                continue

            df = pd.read_csv(pred_path)
            y_true  = df["y_true"].values
            y_proba = df["y_proba"].values

            best_thr, _ = find_best_threshold(y_true, y_proba, OBJECTIVE, RECALL_FLOOR)

            # apply tuned threshold and recompute all metrics
            y_pred_new = (y_proba >= best_thr).astype(int)
            metrics = compute_metrics(y_true, y_pred_new, y_proba)

            row = {
                "Model":     config.MODEL_LABELS[model],
                "Dataset":   config.DATASET_LABELS[dataset],
                "Threshold": round(best_thr, 3),
                "Accuracy":  round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall":    round(metrics["recall"], 4),
                "F1":        round(metrics["f1"], 4),
                "ROC-AUC":   round(metrics["roc_auc"], 4),
                "PR-AUC":    round(metrics["pr_auc"], 4),
            }
            rows.append(row)

            print(f"  {dataset:<5} {model:<4}  threshold={best_thr:.2f}  "
                  f"F1={metrics['f1']:.4f}  P={metrics['precision']:.4f}  R={metrics['recall']:.4f}")

    if not rows:
        print("No prediction files found")
        return

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(
        config.METRICS_DIR,
        f"test_results_tuned_threshold_{OBJECTIVE}.csv"
    )
    out_df.to_csv(out_path, index=False)

    print(f"\n{'=' * 90}")
    print(out_df.to_string(index=False))
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    tune_thresholds()