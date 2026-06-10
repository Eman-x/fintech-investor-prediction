"""Loading and cleaning the extracted session dataset."""

from pathlib import Path
from typing import Union

import pandas as pd

from .config import FEATURES, TARGET, TARGET_CLASSES


def load_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """Load the session-level dataset (supports plain CSV and .csv.gz)."""
    df = pd.read_csv(path, index_col=0)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize blank path segments and drop rows with an unknown target."""
    df = df.copy()
    for col in ("path1", "path2", "path3"):
        df[col] = df[col].fillna("none").astype(str).str.strip()
        df.loc[df[col] == "", col] = "none"
    df = df[df[TARGET].isin(TARGET_CLASSES)]
    return df


def split_features_target(df: pd.DataFrame) -> "tuple[pd.DataFrame, pd.Series]":
    X = df[FEATURES]
    y = df[TARGET].map(TARGET_CLASSES)
    return X, y
