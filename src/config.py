import os



SEED = 42



# Paths

PROJECT_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR      = os.path.join(PROJECT_ROOT, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results")

# Input dataset paths (imputed CSVs, output of imputation.py)
DATA_PATHS = {
    "base": os.path.join(PROCESSED_DIR, "base_dataset_imputed.csv"),
    "full": os.path.join(PROCESSED_DIR, "full_dataset_imputed.csv"),
}

# Output subdirectories p
METRICS_DIR     = os.path.join(RESULTS_DIR, "metrics")
PLOTS_DIR       = os.path.join(RESULTS_DIR, "plots")
PREDICTIONS_DIR = os.path.join(RESULTS_DIR, "predictions")
LOGS_DIR        = os.path.join(RESULTS_DIR, "logs")
TUNING_DIR      = os.path.join(RESULTS_DIR, "tuning")  # for later, when we add Optuna

# Trained model artifacts 
MODELS_DIR      = os.path.join(PROJECT_ROOT, "models")

ALL_OUTPUT_DIRS = [
    METRICS_DIR, PLOTS_DIR, PREDICTIONS_DIR,
    MODELS_DIR, LOGS_DIR, TUNING_DIR,
]



TARGET    = "Heart_Disease"
DROP_COLS = ["SEQN", "Heart_Disease"]  # dropped from feature matrix



# Splits and cross-validation

TEST_SIZE = 0.20
N_FOLDS   = 5



DATASETS = ["base", "full"]
MODELS   = ["lr", "rf", "xgb", "svm", "mlp"]


DATASET_LABELS = {
    "base": "Base Dataset (Traditional Risk Factors)",
    "full": "Full Dataset (+ Psychobehavioral Factors)",
}

MODEL_LABELS = {
    "lr":  "Logistic Regression",
    "rf":  "Random Forest",
    "xgb": "XGBoost",
    "svm": "SVM (RBF)",
    "mlp": "MLP (Keras)",
}



# Metrics


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
]


PRIMARY_METRIC = "roc_auc"