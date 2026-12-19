"""Détection d'anomalies : univariée (IQR, z-score robuste) et multivariée (Isolation Forest)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from src.config import RANDOM_STATE


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Règle de Tukey : hors de [Q1 − k·IQR ; Q3 + k·IQR]."""
    x = s.astype(float)
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((x < q1 - k * iqr) | (x > q3 + k * iqr)).fillna(False)


def robust_zscore(s: pd.Series) -> pd.Series:
    """z-score robuste (médiane et MAD) : insensible aux valeurs extrêmes elles-mêmes."""
    x = s.astype(float)
    med = x.median()
    mad = (x - med).abs().median()
    if not mad or not np.isfinite(mad):
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (x - med) / mad


def zscore_outliers(s: pd.Series, threshold: float = 3.5) -> pd.Series:
    return (robust_zscore(s).abs() > threshold).fillna(False)


def isolation_forest_scores(
    df: pd.DataFrame, columns: list[str], contamination: float = 0.05
) -> tuple[pd.Series, pd.Series]:
    """Retourne (est_anomalie, score) ; score élevé = plus atypique."""
    X = df[columns].astype(float)
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RobustScaler(),
        IsolationForest(contamination=contamination, random_state=RANDOM_STATE, n_estimators=200),
    )
    labels = model.fit_predict(X)
    scores = -model.decision_function(X)
    return pd.Series(labels == -1, index=df.index), pd.Series(scores, index=df.index)


def outlier_summary(df: pd.DataFrame, columns: list[str], method: str, **kwargs: float) -> pd.DataFrame:
    rows = []
    for col in columns:
        s = df[col]
        mask = iqr_outliers(s, kwargs.get("k", 1.5)) if method == "iqr" else zscore_outliers(s, kwargs.get("threshold", 3.5))
        n = int(mask.sum())
        rows.append(
            {
                "variable": col,
                "anomalies": n,
                "anomalies_%": round(100 * n / max(s.notna().sum(), 1), 2),
                "min_anomalie": s[mask].min() if n else np.nan,
                "max_anomalie": s[mask].max() if n else np.nan,
            }
        )
    return pd.DataFrame(rows)
