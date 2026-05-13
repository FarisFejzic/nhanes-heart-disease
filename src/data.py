import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_dataset(name):

    if name not in config.DATA_PATHS:
        valid = list(config.DATA_PATHS.keys())
        raise ValueError(f"Unknown dataset '{name}'. Valid options: {valid}")

    path = config.DATA_PATHS[name]
    df = pd.read_csv(path)

    # Separate features and target
    X = df.drop(columns=config.DROP_COLS, errors="ignore")
    y = df[config.TARGET]

    # Same split every time, same split for every model.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.SEED,
    )

    return X_train, X_test, y_train, y_test


def summarize_split(name, X_train, X_test, y_train, y_test):
    label = config.DATASET_LABELS.get(name, name)
    total = len(X_train) + len(X_test)

    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"{'=' * 60}")
    print(f"  Total samples : {total}")
    print(f"  Features      : {X_train.shape[1]}")
    print(f"  Train size    : {len(X_train)} ({len(X_train) / total:.0%})")
    print(f"  Test size     : {len(X_test)} ({len(X_test) / total:.0%})")
    print(f"  Class balance (train):")
    print(f"    Healthy (0) : {(y_train == 0).sum():>4}  ({(y_train == 0).mean():.1%})")
    print(f"    Sick    (1) : {(y_train == 1).sum():>4}  ({(y_train == 1).mean():.1%})")