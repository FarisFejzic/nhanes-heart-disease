import os
import numpy as np
import pandas as pd
from scipy import stats

from src import config


# wilcoxon on per-fold PR-AUC (primary metric — more appropriate for imbalanced data)

def run_wilcoxon(metric="pr_auc"):
    cv_path = os.path.join(config.METRICS_DIR, "cv_results_tuned.csv")
    cv = pd.read_csv(cv_path)
    cv = cv[cv["metric"] == metric]

    rows = []
    all_base = []
    all_full = []

    for model in config.MODELS:
        base_folds = cv[(cv["model"] == model) & (cv["dataset"] == "base")].sort_values("fold")["value"].values
        full_folds = cv[(cv["model"] == model) & (cv["dataset"] == "full")].sort_values("fold")["value"].values

        stat, pval = stats.wilcoxon(full_folds, base_folds, alternative="greater")

        rows.append({
            "Model":       config.MODEL_LABELS[model],
            "Base mean":   round(base_folds.mean(), 4),
            "Full mean":   round(full_folds.mean(), 4),
            "Delta":       round(full_folds.mean() - base_folds.mean(), 4),
            "Statistic":   round(stat, 2),
            "p-value":     round(pval, 4),
            "Significant": "Yes" if pval < 0.05 else "No",
        })

        all_base.extend(base_folds)
        all_full.extend(full_folds)

    stat_p, pval_p = stats.wilcoxon(all_full, all_base, alternative="greater")

    df = pd.DataFrame(rows)
    label = metric.upper().replace("_", "-")
    print("=" * 90)
    print(f"WILCOXON SIGNED-RANK TEST — per-fold {label}, Full vs Base")
    print("(one-sided alternative: Full > Base)")
    print("=" * 90)
    print(df.to_string(index=False))
    print()
    print(f"  Pooled across all 25 paired observations (5 models × 5 folds):")
    print(f"    statistic = {stat_p:.2f}   p-value = {pval_p:.4f}   significant = {'Yes' if pval_p < 0.05 else 'No'}")

    out_path = os.path.join(config.METRICS_DIR, f"wilcoxon_{metric}_tuned.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

    return df


# delong's test — roc-auc only (mathematically specific to roc curves)

def delong_roc_test(y_true, y_proba_a, y_proba_b):
    y_true    = np.asarray(y_true).astype(int)
    y_proba_a = np.asarray(y_proba_a)
    y_proba_b = np.asarray(y_proba_b)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n = len(pos_idx)
    m = len(neg_idx)

    def compute_vw(proba):
        diff = proba[pos_idx][:, None] - proba[neg_idx][None, :]
        indicator = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
        return indicator.mean(axis=1), indicator.mean(axis=0)

    V_a, W_a = compute_vw(y_proba_a)
    V_b, W_b = compute_vw(y_proba_b)

    auc_a = V_a.mean()
    auc_b = V_b.mean()

    var_a = V_a.var(ddof=1) / n + W_a.var(ddof=1) / m
    var_b = V_b.var(ddof=1) / n + W_b.var(ddof=1) / m
    cov   = np.cov(V_a, V_b, ddof=1)[0, 1] / n + np.cov(W_a, W_b, ddof=1)[0, 1] / m
    var_diff = var_a + var_b - 2 * cov

    if var_diff <= 0:
        return auc_a, auc_b, 0.0, 1.0

    z    = (auc_a - auc_b) / np.sqrt(var_diff)
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    return auc_a, auc_b, z, pval


def run_delong(use_tuned=True):
    suffix = "_tuned" if use_tuned else ""
    rows = []

    for model in config.MODELS:
        base_path = os.path.join(config.PREDICTIONS_DIR, f"base_{model}{suffix}.csv")
        full_path = os.path.join(config.PREDICTIONS_DIR, f"full_{model}{suffix}.csv")

        if not (os.path.exists(base_path) and os.path.exists(full_path)):
            print(f"  missing predictions for {model}")
            continue

        df_base = pd.read_csv(base_path)
        df_full = pd.read_csv(full_path)

        if not np.array_equal(df_base["y_true"].values, df_full["y_true"].values):
            print(f"  WARNING: y_true mismatch for {model}, skipping")
            continue

        auc_base, auc_full, z, pval = delong_roc_test(
            df_base["y_true"].values,
            df_base["y_proba"].values,
            df_full["y_proba"].values,
        )

        rows.append({
            "Model":       config.MODEL_LABELS[model],
            "AUC Base":    round(auc_base, 4),
            "AUC Full":    round(auc_full, 4),
            "Delta":       round(auc_full - auc_base, 4),
            "Z-statistic": round(z, 3),
            "p-value":     round(pval, 4),
            "Significant": "Yes" if pval < 0.05 else "No",
        })

    if not rows:
        print("  No predictions found")
        return

    df = pd.DataFrame(rows)
    print("=" * 90)
    print(f"DELONG'S TEST — test-set ROC-AUC, Base vs Full ({'tuned' if use_tuned else 'default'} models)")
    print("(two-sided — note: DeLong is ROC-AUC specific, secondary evidence only)")
    print("=" * 90)
    print(df.to_string(index=False))

    out_path = os.path.join(config.METRICS_DIR, f"delong_results{suffix}.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

    return df


if __name__ == "__main__":
    # primary: wilcoxon on PR-AUC
    print()
    run_wilcoxon(metric="pr_auc")

    # secondary: wilcoxon on ROC-AUC for comparison
    print("\n")
    run_wilcoxon(metric="roc_auc")

    print("\n")
    run_wilcoxon(metric="recall")

    # supplementary: delong on test set (roc-auc specific)
    print("\n")
    run_delong(use_tuned=True)