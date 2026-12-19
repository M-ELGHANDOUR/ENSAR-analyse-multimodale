"""Validation de la qualité des données et nettoyage traçable."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

from src.core.tabular.loader import column_kinds


class Severity(StrEnum):
    INFO = "info"
    WARNING = "attention"
    CRITICAL = "critique"


@dataclass(frozen=True, slots=True)
class Issue:
    severity: Severity
    column: str | None
    message: str


@dataclass(slots=True)
class QualityReport:
    n_rows: int
    n_cols: int
    n_duplicates: int
    n_missing: int
    memory_bytes: int
    columns: pd.DataFrame
    issues: list[Issue]
    completeness: float
    uniqueness: float
    consistency: float

    @property
    def score(self) -> float:
        """Score global 0-100 (moyenne pondérée des trois dimensions)."""
        return round(100 * (0.5 * self.completeness + 0.25 * self.uniqueness + 0.25 * self.consistency), 1)


def _mixed_type_ratio(s: pd.Series) -> float:
    """Part des valeurs d'une colonne texte qui ressemblent à des nombres (et inversement)."""
    txt = s.dropna().astype(str).str.strip()
    if txt.empty:
        return 0.0
    numeric_like = txt.str.fullmatch(r"-?\d+([.,]\d+)?").mean()
    return float(min(numeric_like, 1 - numeric_like))


def short_text_columns(df: pd.DataFrame) -> list[str]:
    """Colonnes catégorielles + colonnes texte à valeurs courtes (villes, statuts…)."""
    kinds = column_kinds(df)
    short = [c for c in kinds["text"] if df[c].dropna().astype(str).str.len().mean() <= 30]
    return kinds["categorical"] + short


def build_quality_report(df: pd.DataFrame) -> QualityReport:
    n_rows, n_cols = df.shape
    kinds = column_kinds(df)
    kind_of = {c: k for k, cols in kinds.items() for c in cols}
    short_text = set(short_text_columns(df))
    issues: list[Issue] = []
    rows = []
    mixed_cols = 0

    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        pct_missing = n_missing / n_rows if n_rows else 0.0
        n_unique = int(s.nunique(dropna=True))
        kind = kind_of.get(col, "text")
        rows.append(
            {
                "colonne": col,
                "type_pandas": str(s.dtype),
                "nature": {
                    "numeric": "numérique",
                    "categorical": "catégorielle",
                    "datetime": "date",
                    "boolean": "booléen",
                    "text": "texte libre",
                }[kind],
                "manquants": n_missing,
                "manquants_%": round(100 * pct_missing, 2),
                "valeurs_uniques": n_unique,
                "exemple": next((str(v) for v in s.dropna().head(1)), ""),
            }
        )
        if pct_missing >= 0.5:
            issues.append(Issue(Severity.CRITICAL, col, f"{pct_missing:.0%} de valeurs manquantes."))
        elif pct_missing >= 0.05:
            issues.append(Issue(Severity.WARNING, col, f"{pct_missing:.0%} de valeurs manquantes."))
        if n_unique == 1 and n_rows > 1:
            issues.append(Issue(Severity.WARNING, col, "Colonne constante (aucune information)."))
        if col in short_text:
            values = s.dropna().astype(str)
            n_norm = values.str.strip().str.lower().nunique()
            if n_norm < values.nunique():
                issues.append(
                    Issue(
                        Severity.WARNING,
                        col,
                        f"{values.nunique() - n_norm} variante(s) de casse/espaces (ex. « sud » vs « Sud »).",
                    )
                )
        if kind in {"text", "categorical"} and _mixed_type_ratio(s) > 0.05:
            mixed_cols += 1
            issues.append(Issue(Severity.WARNING, col, "Types mélangés (texte et nombres)."))
        if kind == "text" and n_unique == n_rows and n_rows > 20:
            issues.append(Issue(Severity.INFO, col, "Identifiant probable (toutes les valeurs sont uniques)."))
        if kind == "numeric":
            x = s.dropna().astype(float)
            if len(x) > 3 and x.std() > 0 and abs(x.skew()) > 2:
                issues.append(Issue(Severity.INFO, col, f"Distribution très asymétrique (skew = {x.skew():.1f})."))

    n_dupes = int(df.duplicated().sum())
    if n_dupes:
        issues.append(Issue(Severity.WARNING, None, f"{n_dupes} ligne(s) dupliquée(s)."))

    n_missing_total = int(df.isna().sum().sum())
    cells = max(n_rows * n_cols, 1)
    return QualityReport(
        n_rows=n_rows,
        n_cols=n_cols,
        n_duplicates=n_dupes,
        n_missing=n_missing_total,
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        columns=pd.DataFrame(rows),
        issues=sorted(issues, key=lambda i: [Severity.CRITICAL, Severity.WARNING, Severity.INFO].index(i.severity)),
        completeness=1 - n_missing_total / cells,
        uniqueness=1 - n_dupes / max(n_rows, 1),
        consistency=1 - mixed_cols / max(n_cols, 1),
    )


# --------------------------------------------------------------------------- #
# Nettoyage : chaque étape est une fonction pure + une entrée de journal
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CleaningLog:
    steps: list[str] = field(default_factory=list)

    def add(self, message: str) -> None:
        self.steps.append(message)


CleaningStep = Callable[[pd.DataFrame, CleaningLog], pd.DataFrame]


def drop_duplicates(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    out = df.drop_duplicates(ignore_index=True)
    log.add(f"Doublons supprimés : {len(df) - len(out)} ligne(s).")
    return out


def drop_sparse_columns(threshold: float) -> CleaningStep:
    def step(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
        ratio = df.isna().mean()
        to_drop = ratio[ratio > threshold].index.tolist()
        log.add(f"Colonnes avec > {threshold:.0%} de manquants supprimées : {to_drop or 'aucune'}.")
        return df.drop(columns=to_drop)

    return step


def impute_missing(numeric_strategy: str = "median", categorical_strategy: str = "mode") -> CleaningStep:
    """Imputation simple. NB : pour un modèle prédictif, imputer DANS le pipeline (cf. modeling.py)."""

    def step(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
        out = df.copy()
        kinds = column_kinds(out)
        filled = 0
        for col in kinds["numeric"]:
            n = int(out[col].isna().sum())
            if n == 0:
                continue
            value = out[col].median() if numeric_strategy == "median" else out[col].mean()
            if pd.api.types.is_integer_dtype(out[col]):
                value = round(value)
            out[col] = out[col].fillna(value)
            filled += n
        for col in kinds["categorical"] + kinds["boolean"] + kinds["text"]:
            n = int(out[col].isna().sum())
            if n == 0 or out[col].dropna().empty:
                continue
            fill = out[col].mode(dropna=True).iloc[0] if categorical_strategy == "mode" else "Inconnu"
            if isinstance(out[col].dtype, pd.CategoricalDtype) and fill not in out[col].cat.categories:
                out[col] = out[col].cat.add_categories([fill])
            out[col] = out[col].fillna(fill)
            filled += n
        log.add(
            f"Imputation : {filled} valeur(s) remplie(s) "
            f"(numérique = {numeric_strategy}, catégoriel = {categorical_strategy})."
        )
        return out

    return step


def drop_rows_with_missing(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    out = df.dropna(ignore_index=True)
    log.add(f"Lignes incomplètes supprimées : {len(df) - len(out)}.")
    return out


def normalize_text_columns(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Espaces superflus retirés et casse harmonisée sur les colonnes catégorielles."""
    out = df.copy()
    categorical = set(column_kinds(out)["categorical"])
    cols = short_text_columns(out)
    for col in cols:
        s = out[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        # Harmonise uniquement la casse des variantes d'une même valeur (« paris » / « Paris »).
        canonical = s.dropna().groupby(s.dropna().str.lower()).agg(lambda v: v.value_counts().index[0])
        s = s.str.lower().map(canonical).astype("string")
        out[col] = s.astype("category") if col in categorical else s
    log.add(f"Texte normalisé (espaces, variantes de casse) sur {len(cols)} colonne(s).")
    return out


def winsorize_outliers(k: float = 1.5) -> CleaningStep:
    def step(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
        out = df.copy()
        capped = 0
        for col in column_kinds(out)["numeric"]:
            x = out[col].astype(float)
            q1, q3 = x.quantile([0.25, 0.75])
            iqr = q3 - q1
            if not np.isfinite(iqr) or iqr == 0:
                continue
            lo, hi = q1 - k * iqr, q3 + k * iqr
            capped += int(((x < lo) | (x > hi)).sum())
            clipped = x.clip(lo, hi)
            out[col] = clipped.round().astype("Int64") if pd.api.types.is_integer_dtype(df[col]) else clipped
        log.add(f"Valeurs extrêmes plafonnées (IQR × {k}) : {capped}.")
        return out

    return step


def run_cleaning(df: pd.DataFrame, steps: list[CleaningStep]) -> tuple[pd.DataFrame, CleaningLog]:
    log = CleaningLog()
    out = df
    for step in steps:
        out = step(out, log)
    log.add(f"Résultat : {out.shape[0]} lignes × {out.shape[1]} colonnes.")
    return out, log
