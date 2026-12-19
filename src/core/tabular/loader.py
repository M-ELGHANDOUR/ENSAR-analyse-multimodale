"""Lecture robuste de CSV et inférence de types.

Points traités (fréquents avec des exports Excel français) :
- encodage (UTF-8, UTF-8 BOM, Windows-1252/Latin-1) ;
- séparateur (`,` `;` tabulation `|`) ;
- décimale à virgule (`3,14`) et séparateur de milliers (espace) ;
- dates au format jour/mois/année ;
- booléens textuels (oui/non, vrai/faux, yes/no).
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from charset_normalizer import from_bytes

from src.config import MAX_CSV_MB
from src.core.exceptions import DataLoadError
from src.core.utils import get_logger, timed

logger = get_logger(__name__)

_CANDIDATE_SEPARATORS = [",", ";", "\t", "|"]
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d/%m/%Y %H:%M:%S",
    "%m/%d/%Y",
)
_BOOL_MAP = {
    "oui": True,
    "non": False,
    "vrai": True,
    "faux": False,
    "yes": True,
    "no": False,
    "true": True,
    "false": False,
}
_LATIN_SINGLE_BYTE = {
    "cp1250",
    "cp1252",
    "cp1254",
    "cp1257",
    "latin_1",
    "iso8859_2",
    "iso8859_15",
    "mac_roman",
    "mac_latin2",
}
_NUMERIC_JUNK_RE = re.compile(r"[\s\u00a0\u202f€$£%]")


@dataclass(frozen=True, slots=True)
class CSVFormat:
    """Paramètres de lecture détectés (ou forcés par l'utilisateur)."""

    encoding: str = "utf-8"
    sep: str = ","
    decimal: str = "."

    def describe(self) -> str:
        sep_name = {",": "virgule", ";": "point-virgule", "\t": "tabulation", "|": "barre verticale"}
        return f"encodage {self.encoding}, séparateur {sep_name.get(self.sep, repr(self.sep))}, décimale « {self.decimal} »"


@dataclass(slots=True)
class TypeConversion:
    column: str
    from_type: str
    to_type: str
    success_rate: float


@dataclass(slots=True)
class LoadResult:
    df: pd.DataFrame
    fmt: CSVFormat
    conversions: list[TypeConversion] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Détection du format
# --------------------------------------------------------------------------- #
def detect_encoding(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    try:
        raw[:200_000].decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        best = from_bytes(raw[:200_000]).best()
        if best is None or best.encoding in _LATIN_SINGLE_BYTE:
            # Ambiguïté fréquente entre encodages latins sur de petits fichiers : on privilégie
            # Windows-1252 (exports Excel français : é, è, œ, €…). Modifiable dans « Options de lecture ».
            return "cp1252"
        return best.encoding


def detect_separator(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters="".join(_CANDIDATE_SEPARATORS)).delimiter
    except csv.Error:
        # Repli : séparateur le plus régulier d'une ligne à l'autre.
        lines = [ln for ln in sample.splitlines()[:50] if ln.strip()]
        best, best_score = ",", -1.0
        for sep in _CANDIDATE_SEPARATORS:
            counts = [ln.count(sep) for ln in lines]
            if not counts or max(counts) == 0:
                continue
            score = np.mean(counts) / (1 + np.std(counts))
            if score > best_score:
                best, best_score = sep, score
        return best


def detect_decimal(sample: str, sep: str) -> str:
    if sep == ",":
        return "."
    comma_nums = len(re.findall(r"(?<![\d.,])-?\d+,\d+(?![\d,])", sample))
    dot_nums = len(re.findall(r"(?<![\d.,])-?\d+\.\d+(?![\d.])", sample))
    return "," if comma_nums > dot_nums else "."


def sniff_format(raw: bytes) -> CSVFormat:
    encoding = detect_encoding(raw)
    sample = raw[:100_000].decode(encoding, errors="replace")
    sep = detect_separator(sample)
    return CSVFormat(encoding=encoding, sep=sep, decimal=detect_decimal(sample, sep))


# --------------------------------------------------------------------------- #
# Inférence de types
# --------------------------------------------------------------------------- #
def _is_textual(s: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _try_numeric(s: pd.Series, decimal: str) -> pd.Series | None:
    txt = s.dropna().astype(str).str.strip()
    if txt.empty:
        return None
    # Codes à zéro initial (codes postaux, téléphones, identifiants) : on garde le texte.
    if txt.str.match(r"^0\d").any():
        return None
    cleaned = txt.str.replace(_NUMERIC_JUNK_RE, "", regex=True)
    if decimal == ",":
        cleaned = cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    converted = pd.to_numeric(cleaned, errors="coerce")
    if converted.notna().mean() < 0.95:
        return None
    full = pd.Series(np.nan, index=s.index, dtype="float64")
    full.loc[converted.index] = converted.to_numpy(dtype="float64")
    if np.all(np.isfinite(full.dropna())) and (full.dropna() % 1 == 0).all():
        return full.astype("Int64")
    return full


def _try_datetime(s: pd.Series) -> tuple[pd.Series, float] | None:
    txt = s.dropna().astype(str).str.strip()
    if txt.empty or not txt.str.contains(r"\d", regex=True).all():
        return None
    sample = txt.head(500)
    best_fmt, best_rate = None, 0.0
    for fmt in _DATE_FORMATS:
        rate = pd.to_datetime(sample, format=fmt, errors="coerce").notna().mean()
        if rate > best_rate:
            best_fmt, best_rate = fmt, rate
    if best_fmt is None or best_rate < 0.9:
        return None
    parsed = pd.to_datetime(s.astype("string").str.strip(), format=best_fmt, errors="coerce")
    rate = parsed[s.notna()].notna().mean()
    return (parsed, float(rate)) if rate >= 0.9 else None


def _try_bool(s: pd.Series) -> pd.Series | None:
    txt = s.dropna().astype(str).str.strip().str.lower()
    if txt.empty or not txt.isin(_BOOL_MAP.keys()).all():
        return None
    return s.astype("string").str.strip().str.lower().map(_BOOL_MAP).astype("boolean")


_IDENTIFIER_NAME_RE = re.compile(
    r"(^|[_\s-])(id|code|zip|cp|tel|telephone|phone|siret|siren|iban|ref|reference|matricule)($|[_\s-])",
    re.IGNORECASE,
)


def infer_types(df: pd.DataFrame, decimal: str = ".") -> tuple[pd.DataFrame, list[TypeConversion]]:
    """Convertit les colonnes textuelles qui sont en réalité numériques, dates ou booléens."""
    out = df.copy()
    conversions: list[TypeConversion] = []
    for col in out.columns:
        s = out[col]
        if not _is_textual(s):
            continue
        if _IDENTIFIER_NAME_RE.search(str(col)):
            out[col] = s.astype("string").str.strip()  # identifiant : jamais converti en nombre
            continue
        if s.notna().sum() == 0:
            continue
        stripped = s.astype("string").str.strip().replace("", pd.NA)
        if (as_bool := _try_bool(stripped)) is not None:
            out[col] = as_bool
            conversions.append(TypeConversion(col, "texte", "booléen", 1.0))
            continue
        if (as_num := _try_numeric(stripped, decimal)) is not None:
            rate = float(as_num[stripped.notna()].notna().mean())
            out[col] = as_num
            conversions.append(TypeConversion(col, "texte", "numérique", rate))
            continue
        if (as_date := _try_datetime(stripped)) is not None:
            out[col], rate = as_date
            conversions.append(TypeConversion(col, "texte", "date", rate))
            continue
        out[col] = stripped
        n_unique = stripped.nunique(dropna=True)
        if 0 < n_unique <= max(50, int(0.05 * len(stripped))) and n_unique < len(stripped) * 0.5:
            out[col] = stripped.astype("category")
            conversions.append(TypeConversion(col, "texte", "catégorie", 1.0))
    return out, conversions


# --------------------------------------------------------------------------- #
# Point d'entrée
# --------------------------------------------------------------------------- #
@timed
def load_csv(raw: bytes, fmt: CSVFormat | None = None, infer: bool = True) -> LoadResult:
    """Lit un CSV depuis des octets. Lève `DataLoadError` avec un message clair."""
    if not raw or not raw.strip():
        raise DataLoadError("Le fichier est vide.")
    if len(raw) > MAX_CSV_MB * 1024 * 1024:
        raise DataLoadError(f"Fichier trop volumineux (> {MAX_CSV_MB} Mo).")

    fmt = fmt or sniff_format(raw)
    try:
        df = pd.read_csv(
            io.BytesIO(raw),
            sep=fmt.sep,
            encoding=fmt.encoding,
            dtype=str,  # on lit tout en texte puis on infère nous-mêmes (contrôle total)
            keep_default_na=True,
            na_values=["", "NA", "N/A", "n/a", "NaN", "nan", "null", "NULL", "None", "-", "?"],
            skipinitialspace=True,
            on_bad_lines="warn",
            engine="python" if len(fmt.sep) > 1 else "c",
        )
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise DataLoadError(f"Lecture impossible ({fmt.describe()}) : {exc}") from exc

    if df.empty or df.shape[1] == 0:
        raise DataLoadError("Aucune donnée exploitable dans le fichier.")

    df.columns = _clean_column_names(df.columns)
    conversions: list[TypeConversion] = []
    if infer:
        df, conversions = infer_types(df, fmt.decimal)
    logger.info("CSV chargé : %d lignes × %d colonnes (%s)", *df.shape, fmt.describe())
    return LoadResult(df=df, fmt=fmt, conversions=conversions)


def _clean_column_names(columns: pd.Index) -> list[str]:
    """Noms de colonnes nettoyés et uniques (évite les doublons d'en-tête)."""
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for i, c in enumerate(columns):
        name = re.sub(r"\s+", " ", str(c)).strip() or f"colonne_{i + 1}"
        if name.startswith("Unnamed:"):
            name = f"colonne_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    return cleaned


def column_kinds(df: pd.DataFrame) -> dict[str, list[str]]:
    """Regroupe les colonnes par nature : numériques, catégorielles, dates, booléens, texte libre."""
    kinds: dict[str, list[str]] = {"numeric": [], "categorical": [], "datetime": [], "boolean": [], "text": []}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            kinds["boolean"].append(col)
        elif pd.api.types.is_numeric_dtype(s):
            kinds["numeric"].append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            kinds["datetime"].append(col)
        elif isinstance(s.dtype, pd.CategoricalDtype):
            kinds["categorical"].append(col)
        else:
            avg_len = s.dropna().astype(str).str.len().mean() if s.notna().any() else 0
            nunique = s.nunique(dropna=True)
            if avg_len > 40 or nunique > 0.5 * max(len(s), 1):
                kinds["text"].append(col)
            else:
                kinds["categorical"].append(col)
    return kinds
