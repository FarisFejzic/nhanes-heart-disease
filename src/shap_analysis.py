import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src import config
from src.data import load_dataset


# psychobehavioral features — the six added in the Full dataset
PSYCHO_FEATURES = [
    "Average_Sleep", "Sleep_Jetlag",
    "Depression_Score", "Depression_Impact",
    "Sedentary_Minutes", "Total_MET_Score",
]

# only run SHAP on these — TreeExplainer and LinearExplainer are fast and exact
# SVM and MLP skipped (KernelExplainer is slow and approximate)
SHAP_MODELS = ["xgb", "rf", "lr"]


def load_model(model_name, dataset="full", tuned=True):
    suffix = "_tuned" if tuned else ""
    path = os.path.join(config.MODELS_DIR, f"{dataset}_{model_name}{suffix}.joblib")
    if not os.path.exists(path):
        # fallback to default
        path = os.path.join(config.MODELS_DIR, f"{dataset}_{model_name}.joblib")
    return joblib.load(path)


def get_shap_values(model_name, model, X_train, X_test):
    if model_name in ("xgb", "rf"):
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_test)
        base_val  = explainer.expected_value

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(np.asarray(base_val).flatten()[1])

    elif model_name == "lr":
        scaler      = model.named_steps["scaler"]
        lr          = model.named_steps["lr"]
        X_tr_scaled = scaler.transform(X_train)
        X_te_scaled = scaler.transform(X_test)
        explainer   = shap.LinearExplainer(lr, X_tr_scaled)
        shap_vals   = explainer.shap_values(X_te_scaled)
        base_val    = explainer.expected_value

    else:
        raise ValueError(f"SHAP not configured for {model_name}")

    return shap_vals, base_val


def plot_beeswarm(shap_vals, X_test, model_name, save_path):
    plt.figure()
    shap.summary_plot(
        shap_vals, X_test,
        show=False,
        max_display=20,
    )
    plt.title(
        f"SHAP Summary — {config.MODEL_LABELS[model_name]} (Full Dataset)",
        fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_bar_highlighted(shap_vals, feature_names, model_name, save_path):
    mean_abs = np.abs(shap_vals).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature":    feature_names,
        "importance": mean_abs,
    }).sort_values("importance", ascending=True)

    colors = [
        "#e74c3c" if f in PSYCHO_FEATURES else "#2980b9"
        for f in importance_df["feature"]
    ]

    fig, ax = plt.subplots(figsize=(8, 10))
    bars = ax.barh(importance_df["feature"], importance_df["importance"], color=colors)

    # legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", label="Psychobehavioral"),
        Patch(facecolor="#2980b9", label="Traditional"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(
        f"Feature Importance — {config.MODEL_LABELS[model_name]} (Full Dataset)",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def print_psycho_ranking(shap_vals, feature_names, model_name):
    mean_abs = np.abs(shap_vals).mean(axis=0)
    ranked = sorted(zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True)

    print(f"\n  {config.MODEL_LABELS[model_name]} — psychobehavioral feature ranks:")
    for rank, (feat, imp) in enumerate(ranked, 1):
        if feat in PSYCHO_FEATURES:
            print(f"    Rank {rank:>2} / {len(ranked)}   {feat:<25}  mean|SHAP| = {imp:.4f}")


def run_shap():
    os.makedirs(config.PLOTS_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_dataset("full")
    feature_names = list(X_test.columns)

    print("=" * 70)
    print("  SHAP ANALYSIS — Full Dataset")
    print(f"  Models: {SHAP_MODELS}")
    print(f"  Test samples: {len(X_test)}")
    print("=" * 70)

    all_importance = {}

    for model_name in SHAP_MODELS:
        print(f"\n  → {config.MODEL_LABELS[model_name]}")

        try:
            model = load_model(model_name, dataset="full", tuned=True)
        except Exception as e:
            print(f"    could not load model: {e}")
            continue

        # for LR we need raw X; for XGB/RF also raw X (no scaling in pipeline for these)
        X_tr = X_train
        X_te = X_test

        try:
            shap_vals, _ = get_shap_values(model_name, model, X_tr, X_te)
        except Exception as e:
            print(f"    SHAP failed: {e}")
            continue

        # beeswarm
        beeswarm_path = os.path.join(
            config.PLOTS_DIR, f"shap_beeswarm_{model_name}.png"
        )
        plot_beeswarm(shap_vals, X_te, model_name, beeswarm_path)
        print(f"    beeswarm saved: {beeswarm_path}")

        # bar chart
        bar_path = os.path.join(
            config.PLOTS_DIR, f"shap_bar_{model_name}.png"
        )
        plot_bar_highlighted(shap_vals, feature_names, model_name, bar_path)
        print(f"    bar chart saved: {bar_path}")

        # print psycho feature rankings
        print_psycho_ranking(shap_vals, feature_names, model_name)

        # store for combined comparison
        mean_abs = np.abs(shap_vals).mean(axis=0)
        all_importance[model_name] = dict(zip(feature_names, mean_abs))

    # save importance table across all three models
    if all_importance:
        imp_df = pd.DataFrame(all_importance).rename(
            columns={m: config.MODEL_LABELS[m] for m in SHAP_MODELS}
        )
        imp_df.index.name = "Feature"
        imp_df = imp_df.sort_values(list(imp_df.columns)[0], ascending=False)
        out_path = os.path.join(config.METRICS_DIR, "shap_importance.csv")
        imp_df.to_csv(out_path)
        print(f"\n  Combined importance table saved: {out_path}")

        # highlight psycho rows
        print("\n  Psychobehavioral feature importance across models:")
        psycho_rows = imp_df[imp_df.index.isin(PSYCHO_FEATURES)]
        print(psycho_rows.round(4).to_string())


if __name__ == "__main__":
    run_shap()