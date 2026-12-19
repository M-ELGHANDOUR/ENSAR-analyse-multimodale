"""Filtres interactifs déclaratifs (numériques, catégoriels, dates, texte).

Chaque filtre est un objet immuable qui sait produire un masque booléen :
l'interface construit la liste, le cœur l'applique (séparation UI / logique).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol

import pandas as pd


class RowFilter(Protocol):
    column: str

    def mask(self, df: pd.DataFrame) -> pd.Series: ...

    def describe(self) -> str: ...


@dataclass(frozen=True, slots=True)
class NumericRange:
    column: str
    low: float
    high: float
    keep_missing: bool = False

    def mask(self, df: pd.DataFrame) -> pd.Series:
        s = df[self.column].astype(float)
        m = s.between(self.low, self.high)
        return m | s.isna() if self.keep_missing else m.fillna(False)

    def describe(self) -> str:
        return f"{self.column} ∈ [{self.low:g} ; {self.high:g}]"


@dataclass(frozen=True, slots=True)
class CategoryIn:
    column: str
    values: tuple[str, ...]

    def mask(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].astype("string").isin(self.values).fillna(False)

    def describe(self) -> str:
        shown = ", ".join(self.values[:3]) + ("…" if len(self.values) > 3 else "")
        return f"{self.column} ∈ {{{shown}}}"


@dataclass(frozen=True, slots=True)
class DateRange:
    column: str
    start: date
    end: date

    def mask(self, df: pd.DataFrame) -> pd.Series:
        s = pd.to_datetime(df[self.column])
        end_inclusive = pd.Timestamp(self.end) + pd.Timedelta(days=1)
        return ((s >= pd.Timestamp(self.start)) & (s < end_inclusive)).fillna(False)

    def describe(self) -> str:
        return f"{self.column} du {self.start:%d/%m/%Y} au {self.end:%d/%m/%Y}"


@dataclass(frozen=True, slots=True)
class TextContains:
    column: str
    pattern: str
    case_sensitive: bool = False

    def mask(self, df: pd.DataFrame) -> pd.Series:
        return (
            df[self.column].astype("string").str.contains(self.pattern, case=self.case_sensitive, regex=False).fillna(False)
        )

    def describe(self) -> str:
        return f"{self.column} contient « {self.pattern} »"


def apply_filters(df: pd.DataFrame, filters: list[RowFilter]) -> pd.DataFrame:
    if not filters:
        return df
    mask = pd.Series(True, index=df.index)
    for f in filters:
        mask &= f.mask(df).astype(bool)
    return df.loc[mask]
