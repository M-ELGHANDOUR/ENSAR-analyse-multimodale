"""Statistiques textuelles : volumes, richesse lexicale, lisibilité, fréquences, n-grammes."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

import pandas as pd
import pyphen

from src.core.text.preprocessing import TOKEN_RE
from src.core.utils import normalize_unicode

# Découpe en phrases : ponctuation forte suivie d'un espace et d'une majuscule/chiffre/guillemet,
# ou saut de ligne. Les abréviations courantes sont protégées.
_ABBREVIATIONS = ("M.", "Mme.", "Dr.", "etc.", "p.ex.", "cf.", "vs.", "Mr.", "Mrs.", "e.g.", "i.e.", "art.", "n°.")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])[\"»”)]*\s+(?=[\"«“(]?[A-ZÀ-ÖØ-Þ0-9])|\n+")
_VOWEL_GROUPS_RE = re.compile(r"[aeiouyàâäéèêëîïôöùûüÿœæ]+", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    text = normalize_unicode(text).strip()
    if not text:
        return []
    protected = text
    for i, abbr in enumerate(_ABBREVIATIONS):
        protected = protected.replace(abbr, f"\u0000{i}\u0000")
    parts = _SENTENCE_SPLIT_RE.split(protected)
    out = []
    for part in parts:
        for i, abbr in enumerate(_ABBREVIATIONS):
            part = part.replace(f"\u0000{i}\u0000", abbr)
        if part.strip():
            out.append(part.strip())
    return out


@lru_cache(maxsize=4)
def _hyphenator(lang: str) -> pyphen.Pyphen | None:
    code = {"fr": "fr_FR", "en": "en_US"}.get(lang)
    return pyphen.Pyphen(lang=code) if code else None


def count_syllables(word: str, lang: str = "fr") -> int:
    """Approximation : césure Pyphen (dictionnaires LibreOffice), repli sur les groupes de voyelles."""
    h = _hyphenator(lang)
    n = len(h.positions(word)) + 1 if h is not None else len(_VOWEL_GROUPS_RE.findall(word))
    if lang == "fr" and len(word) > 3 and word.lower().endswith(("e", "es", "ent")) and n > 1 and h is None:
        n -= 1  # e muet final
    return max(1, n)


def readability(words: list[str], n_sentences: int, lang: str = "fr") -> tuple[float | None, str]:
    """Flesch (EN) ou adaptation Kandel & Moles (FR). Score ~0 (difficile) à ~100 (facile)."""
    if not words or not n_sentences:
        return None, "—"
    asl = len(words) / n_sentences
    asw = sum(count_syllables(w, lang) for w in words) / len(words)
    score = 207 - 1.015 * asl - 73.6 * asw if lang == "fr" else 206.835 - 1.015 * asl - 84.6 * asw
    if score >= 80:
        level = "Très facile"
    elif score >= 60:
        level = "Facile / standard"
    elif score >= 40:
        level = "Assez difficile"
    else:
        level = "Difficile"
    return round(score, 1), level


@dataclass(frozen=True, slots=True)
class TextStatistics:
    caracteres: int
    caracteres_sans_espaces: int
    mots: int
    mots_uniques: int
    phrases: int
    paragraphes: int
    longueur_moy_mot: float
    mots_par_phrase: float
    diversite_lexicale: float
    hapax: int
    temps_lecture_min: float
    lisibilite: float | None
    niveau_lisibilite: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def compute_statistics(text: str, lang: str = "fr") -> TextStatistics:
    text = normalize_unicode(text)
    words = [w for w in TOKEN_RE.findall(text) if not w[0].isdigit()]
    lowered = [w.lower() for w in words]
    counts = Counter(lowered)
    sentences = split_sentences(text)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    score, level = readability(words, len(sentences), lang)
    n_words = len(words)
    return TextStatistics(
        caracteres=len(text),
        caracteres_sans_espaces=len(re.sub(r"\s", "", text)),
        mots=n_words,
        mots_uniques=len(counts),
        phrases=len(sentences),
        paragraphes=len(paragraphs),
        longueur_moy_mot=round(sum(map(len, words)) / n_words, 2) if n_words else 0.0,
        mots_par_phrase=round(n_words / len(sentences), 1) if sentences else 0.0,
        # TTR : sensible à la longueur ; on l'indique tel quel mais on le commente dans l'UI.
        diversite_lexicale=round(len(counts) / n_words, 3) if n_words else 0.0,
        hapax=sum(1 for c in counts.values() if c == 1),
        temps_lecture_min=round(n_words / 230, 1),
        lisibilite=score,
        niveau_lisibilite=level,
    )


def word_frequencies(tokens: list[str], top_n: int = 20) -> pd.DataFrame:
    counts = Counter(t.lower() for t in tokens)
    total = sum(counts.values()) or 1
    rows = [(w, c, 100 * c / total) for w, c in counts.most_common(top_n)]
    return pd.DataFrame(rows, columns=["mot", "occurrences", "part_%"])


def ngram_frequencies(tokens: list[str], n: int = 2, top_n: int = 20) -> pd.DataFrame:
    grams = Counter(" ".join(tokens[i : i + n]).lower() for i in range(len(tokens) - n + 1))
    return pd.DataFrame(grams.most_common(top_n), columns=["n-gramme", "occurrences"])


def word_length_distribution(tokens: list[str]) -> pd.DataFrame:
    counts = Counter(len(t) for t in tokens)
    return pd.DataFrame(sorted(counts.items()), columns=["longueur", "mots"])
