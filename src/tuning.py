import os
import json
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
from src import config
from src.models import build_model
 
 
# Silence Optuna's per-trial logging (we'll print our own summary)
optuna.logging.set_verbosity(optuna.logging.WARNING)
 
 
# ─────────────────────────────────────────────
# SEARCH SPACES (one function per model)
# ─────────────────────────────────────────────
 
def _lr_space(trial):
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
    }
 
 
def _rf_space(trial):
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":     trial.suggest_categorical("max_features", ["sqrt", "log2"]),
    }
 
 
def _xgb_space(trial):
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        "gamma":            trial.suggest_float("gamma", 1e-3, 5.0, log=True),
    }
 
 
def _svm_space(trial):
    return {
        "C":     trial.suggest_float("C", 1e-2, 1e2, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1e-1, log=True),
    }
 
 
def _mlp_space(trial):
    return {
        "hidden_1":      trial.suggest_categorical("hidden_1", [64, 128, 256]),
        "hidden_2":      trial.suggest_categorical("hidden_2", [32, 64, 128]),
        "dropout":       trial.suggest_float("dropout", 0.1, 0.5),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
        "batch_size":    trial.suggest_categorical("batch_size", [32, 64, 128]),
    }
 
 
SEARCH_SPACES = {
    "lr":  _lr_space,
    "rf":  _rf_space,
    "xgb": _xgb_space,
    "svm": _svm_space,
    "mlp": _mlp_space,
}
 
 
# ─────────────────────────────────────────────
# OBJECTIVE FUNCTION
# ─────────────────────────────────────────────
 
def make_objective(model_name, X_train, y_train, cv):
    """
    Build the Optuna objective function for a given model.
 
    The objective runs k-fold CV with the trial's sampled hyperparameters
    and returns mean ROC-AUC across folds (Optuna maximizes this).
    """
    sample_params = SEARCH_SPACES[model_name]
 
    def objective(trial):
        params = sample_params(trial)
        fold_aucs = []
 
        for fold_train_idx, fold_val_idx in cv.split(X_train, y_train):
            X_fold_tr = X_train.iloc[fold_train_idx]
            X_fold_v  = X_train.iloc[fold_val_idx]
            y_fold_tr = y_train.iloc[fold_train_idx]
            y_fold_v  = y_train.iloc[fold_val_idx]
 
            model = build_model(model_name, y_train=y_fold_tr, params=params)
            model.fit(X_fold_tr, y_fold_tr)
            y_proba = model.predict_proba(X_fold_v)[:, 1]
            fold_aucs.append(roc_auc_score(y_fold_v, y_proba))
 
        return float(np.mean(fold_aucs))
 
    return objective
 
 
# ─────────────────────────────────────────────
# STUDY RUNNER
# ─────────────────────────────────────────────
 
def tune_model(model_name, dataset_name, X_train, y_train, cv, n_trials=50):
    study_name  = f"{dataset_name}_{model_name}"
    db_path     = os.path.join(config.TUNING_DIR, f"{study_name}.db")
    storage_url = f"sqlite:///{db_path}"

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
    )

    completed_trials = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]

    if len(completed_trials) >= n_trials:
        # enough trials already done — use best of first n_trials only
        first_n      = completed_trials[:n_trials]
        best_trial   = max(first_n, key=lambda t: t.value)
        best_params  = best_trial.params
        best_value   = best_trial.value
        print(f"    loaded best params from first {n_trials} trials")
    else:
        # run remaining trials
        remaining  = n_trials - len(completed_trials)
        objective  = make_objective(model_name, X_train, y_train, cv)
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)
        best_params = study.best_params
        best_value  = study.best_value

    json_path = os.path.join(config.TUNING_DIR, f"{study_name}_best_params.json")
    with open(json_path, "w") as f:
        json.dump({
            "model":       model_name,
            "dataset":     dataset_name,
            "best_value":  best_value,
            "best_params": best_params,
            "n_trials":    n_trials,
        }, f, indent=2)

    return best_params, best_value
