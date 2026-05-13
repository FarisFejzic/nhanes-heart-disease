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

def build_model(name, y_train=None):
    builders = {
        "lr":  _make_lr,
        "rf":  _make_rf,
        "xgb": lambda: _make_xgb(y_train),
        "svm": _make_svm,
        "mlp": lambda: _make_mlp(y_train),
    }
    if name not in builders:
        raise ValueError(f"Unknown model name '{name}'. Valid: {config.MODELS}")
    return builders[name]()

def _make_lr():
    """Logistic Regression with StandardScaler pipeline."""
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("lr", lr),
    ])


def _make_rf():
    """Random Forest. No scaling needed (tree-based)."""
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=config.SEED,
        n_jobs=-1,
    )


def _make_xgb(y_train):
    """XGBoost with scale_pos_weight for imbalance. No scaling needed."""
    spw = _compute_scale_pos_weight(y_train) if y_train is not None else 1.0
    return xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=config.SEED,
        n_jobs=-1,
    )


def _make_svm():
    """SVM (RBF) with StandardScaler pipeline. Slowest model."""
    svm = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,  # required for predict_proba
        random_state=config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", svm),
    ])


def _make_mlp(y_train):
    """Keras MLP wrapped via scikeras, with StandardScaler pipeline."""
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
        epochs=50,
        batch_size=64,
        verbose=0,
        validation_split=0.1,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=10,
                restore_best_weights=True,
            ),
        ],
        class_weight=cw_dict,
        random_state=config.SEED,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", mlp),
    ])

def _compute_scale_pos_weight(y):
    """scale_pos_weight = n_neg / n_pos. Used by XGBoost for imbalance."""
    y = np.asarray(y)
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    return float(n_neg) / float(max(n_pos, 1))

def _build_keras_mlp(meta):

    n_features = meta["n_features_in_"]

    model = keras.Sequential([
        keras.layers.Input(shape=(n_features,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model