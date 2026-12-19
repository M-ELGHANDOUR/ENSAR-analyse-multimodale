"""Statistiques descriptives, corrélations et associations."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats as sps


def numeric_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Résumé enrichi : position, dispersion, forme de la distribution."""
    rows = []
    for col in columns:
        x = df[col].dropna().astype(float)
        if x.empty:
            continue
        mean = x.mean()
        rows.append(
            {
                "variable": col,
                "n": int(x.size),
                "manquants": int(df[col].isna().sum()),
                "moyenne": mean,
                "écart-type": x.std(),
                "min": x.min(),
                "Q1": x.quantile(0.25),
                "médiane": x.median(),
                "Q3": x.quantile(0.75),
                "max": x.max(),
                "CV_%": 100 * x.std() / abs(mean) if mean else np.nan,
                "asymétrie": x.skew(),
                "aplatissement": x.kurt(),
            }
        )
    return pd.DataFrame(rows).set_index("variable") if rows else pd.DataFrame()


def categorical_summary(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        vc = s.value_counts()
        p = vc / vc.sum()
        rows.append(
            {
                "variable": col,
                "n": int(s.size),
                "manquants": int(df[col].isna().sum()),
                "modalités": int(vc.size),
                "mode": vc.index[0],
                "fréquence_mode": int(vc.iloc[0]),
                "mode_%": round(100 * p.iloc[0], 1),
                # Entropie normalisée : 0 = une seule modalité, 1 = répartition uniforme.
                "entropie_norm": float(-(p * np.log(p)).sum() / np.log(vc.size)) if vc.size > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("variable") if rows else pd.DataFrame()


def correlation_matrix(df: pd.DataFrame, columns: list[str], method: str = "pearson") -> pd.DataFrame:
    return df[columns].astype(float).corr(method=method)


def top_correlations(corr: pd.DataFrame, df: pd.DataFrame, method: str, n: int = 10) -> pd.DataFrame:
    """Paires les plus corrélées, avec p-value (test de significativité)."""
    test = {"pearson": sps.pearsonr, "spearman": sps.spearmanr, "kendall": sps.kendalltau}[method]
    rows = []
    for a, b in itertools.combinations(corr.columns, 2):
        r = corr.loc[a, b]
        if not np.isfinite(r):
            continue
        pair = df[[a, b]].dropna().astype(float)
        p = test(pair[a], pair[b])[1] if len(pair) > 2 else np.nan
        rows.append({"variable_1": a, "variable_2": b, "r": r, "|r|": abs(r), "p_value": p, "n": len(pair)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("|r|", ascending=False).head(n).drop(columns="|r|").reset_index(drop=True)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V de Cramér corrigé du biais (Bergsma 2013) : association entre deux variables catégorielles."""
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi2 = sps.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else np.nan


def cramers_v_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    m = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for a, b in itertools.combinations(columns, 2):
        v = cramers_v(df[a], df[b])
        m.loc[a, b] = m.loc[b, a] = v
    return m


def group_aggregate(df: pd.DataFrame, by: list[str], measure: str | None, agg: str) -> pd.DataFrame:
    """Agrégation type « tableau croisé dynamique »."""
    if measure is None or agg == "count":
        out = df.groupby(by, observed=True, dropna=False).size().rename("effectif")
    else:
        out = df.groupby(by, observed=True, dropna=False)[measure].agg(agg).rename(f"{agg}({measure})")
    return out.reset_index()


def resample_time_series(df: pd.DataFrame, date_col: str, value_col: str | None, freq: str, agg: str) -> pd.DataFrame:
    """Agrégation temporelle (jour/semaine/mois…) avec moyenne mobile."""
    data = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    if value_col is None or agg == "count":
        series = data.resample(freq).size().rename("effectif")
    else:
        series = data[value_col].astype(float).resample(freq).agg(agg).rename(value_col)
    out = series.to_frame()
    window = 3 if len(out) < 30 else 7
    out["moyenne_mobile"] = out.iloc[:, 0].rolling(window, min_periods=1, center=True).mean()
    return out.reset_index()
