import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

import xgboost as xgb

from tensorflow import keras
from scikeras.wrappers import KerasClassifier

from src import config


# public api

def build_model(name, y_train=None, params=None):
    """Build a model by name. If params is given, it overrides defaults."""
    params = params or {}

    builders = {
        "lr":  lambda: _make_lr(params),
        "rf":  lambda: _make_rf(params),
        "xgb": lambda: _make_xgb(y_train, params),
        "svm": lambda: _make_svm(params),
        "mlp": lambda: _make_mlp(y_train, params),
    }
    if name not in builders:
        raise ValueError(f"Unknown model name '{name}'. Valid: {config.MODELS}")
    return builders[name]()


# model builders

def _make_lr(params):
    lr = LogisticRegression(
        C=params.get("C", 1.0),
        max_iter=1000,
        class_weight="balanced",
        random_state=config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", lr),
    ])


def _make_rf(params):
    return RandomForestClassifier(
        n_estimators      = params.get("n_estimators", 200),
        max_depth         = params.get("max_depth", None),
        min_samples_split = params.get("min_samples_split", 2),
        min_samples_leaf  = params.get("min_samples_leaf", 1),
        max_features      = params.get("max_features", "sqrt"),
        class_weight      = "balanced",
        random_state      = config.SEED,
        n_jobs            = -1,
    )


def _make_xgb(y_train, params):
    spw = _compute_scale_pos_weight(y_train) if y_train is not None else 1.0
    return xgb.XGBClassifier(
        n_estimators     = params.get("n_estimators", 200),
        max_depth        = params.get("max_depth", 6),
        learning_rate    = params.get("learning_rate", 0.1),
        min_child_weight = params.get("min_child_weight", 1),
        subsample        = params.get("subsample", 1.0),
        colsample_bytree = params.get("colsample_bytree", 1.0),
        reg_lambda       = params.get("reg_lambda", 1.0),
        gamma            = params.get("gamma", 0.0),
        scale_pos_weight = spw,
        eval_metric      = "logloss",
        random_state     = config.SEED,
        n_jobs           = -1,
    )


def _make_svm(params):
    svm = SVC(
        kernel       = "rbf",
        C            = params.get("C", 1.0),
        gamma        = params.get("gamma", "scale"),
        class_weight = "balanced",
        probability  = True,
        random_state = config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", svm),
    ])


def _make_mlp(y_train, params):
    if y_train is not None:
        class_weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=np.asarray(y_train),
        )
        cw_dict = {0: float(class_weights[0]), 1: float(class_weights[1])}
    else:
        cw_dict = None

    mlp = KerasClassifier(
        model=_build_keras_mlp,
        model__hidden_1 = params.get("hidden_1", 128),
        model__hidden_2 = params.get("hidden_2", 64),
        model__dropout  = params.get("dropout", 0.3),
        optimizer       = "adam",
        optimizer__learning_rate = params.get("learning_rate", 1e-3),
        epochs          = 50,
        batch_size      = params.get("batch_size", 64),
        validation_split = 0.1,
        verbose         = 0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True,
            ),
        ],
        class_weight = cw_dict,
        random_state = config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", mlp),
    ])


# helpers

def _compute_scale_pos_weight(y):
    y = np.asarray(y)
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    return float(n_neg) / float(max(n_pos, 1))


def _build_keras_mlp(meta, hidden_1=128, hidden_2=64, dropout=0.3):
    """Keras MLP architecture. n_features comes from scikeras meta dict."""
    n_features = meta["n_features_in_"]

    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(hidden_1, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(hidden_2, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(dropout),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model