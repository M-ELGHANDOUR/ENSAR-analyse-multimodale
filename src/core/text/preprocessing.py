"""Nettoyage et prétraitement de texte, configurable et traçable.

Choix méthodologiques :
- tokenisation par expression régulière Unicode (aucun téléchargement de corpus) ;
- gestion des élisions françaises (l', d', qu', j'…) ;
- listes de mots vides `stop-words` (modérées, multilingues), enrichissables ;
- option pour CONSERVER les négations (ne, pas, not…) : les retirer inverse le sens ;
- racinisation Snowball (NLTK) optionnelle.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer
from stop_words import get_stop_words
from unidecode import unidecode

from src.core.utils import normalize_unicode

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
MENTION_RE = re.compile(r"(?<!\w)[@#]\w+")
ELISION_RE = re.compile(r"\b(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu|quoiqu)'", re.IGNORECASE)
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*|\d+(?:[.,]\d+)?", re.UNICODE)
TOKEN_WITH_PUNCT_RE = re.compile(TOKEN_RE.pattern + r"|[^\w\s]", re.UNICODE)
PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}«»“”…–—•·]")

NEGATIONS: dict[str, frozenset[str]] = {
    "fr": frozenset({"ne", "pas", "plus", "jamais", "rien", "aucun", "aucune", "ni", "sans", "non", "guère"}),
    "en": frozenset({"not", "no", "never", "nor", "none", "nothing", "nobody", "neither", "without", "cannot"}),
}
_STEMMER_LANG = {"fr": "french", "en": "english", "es": "spanish", "de": "german", "it": "italian", "pt": "portuguese"}
_STOPWORDS_LANG = {
    "fr": "french",
    "en": "english",
    "es": "spanish",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "ar": "arabic",
    "nl": "dutch",
}


@lru_cache(maxsize=16)
def get_stopwords(lang: str) -> frozenset[str]:
    """Mots vides de la langue (avec et sans accents)."""
    try:
        words = set(get_stop_words(_STOPWORDS_LANG.get(lang, "english")))
    except Exception:  # langue non disponible dans la bibliothèque
        words = set()
    return frozenset(words | {unidecode(w) for w in words})


@dataclass(frozen=True, slots=True)
class CleaningConfig:
    language: str = "fr"
    lowercase: bool = True
    remove_urls: bool = True
    remove_emails: bool = True
    remove_mentions: bool = False
    remove_punctuation: bool = True
    remove_numbers: bool = True
    remove_stopwords: bool = True
    keep_negations: bool = True
    strip_accents: bool = False
    stemming: bool = False
    min_token_length: int = 2
    extra_stopwords: frozenset[str] = field(default_factory=frozenset)
    keep_words: frozenset[str] = field(default_factory=frozenset)


@dataclass(slots=True)
class PreprocessingTrace:
    """Nombre de jetons après chaque étape : rend le nettoyage explicable."""

    steps: list[tuple[str, int]] = field(default_factory=list)

    def add(self, name: str, n: int) -> None:
        self.steps.append((name, n))


class TextPreprocessor:
    """Prétraitement réutilisable : `clean()` renvoie le texte, `tokens()` la liste de jetons."""

    def __init__(self, config: CleaningConfig | None = None) -> None:
        self.config = config or CleaningConfig()
        cfg = self.config
        stop = set(get_stopwords(cfg.language)) | {w.lower() for w in cfg.extra_stopwords}
        if cfg.keep_negations:
            stop -= NEGATIONS.get(cfg.language, frozenset())
        stop -= {w.lower() for w in cfg.keep_words}
        self._stopwords = frozenset(stop)
        lang = _STEMMER_LANG.get(cfg.language)
        self._stemmer = SnowballStemmer(lang) if (cfg.stemming and lang) else None

    @property
    def stopwords(self) -> frozenset[str]:
        return self._stopwords

    def _pre_clean(self, text: str) -> str:
        cfg = self.config
        text = normalize_unicode(text)
        if cfg.remove_urls:
            text = URL_RE.sub(" ", text)
        if cfg.remove_emails:
            text = EMAIL_RE.sub(" ", text)
        if cfg.remove_mentions:
            text = MENTION_RE.sub(" ", text)
        if cfg.lowercase:
            text = text.lower()
        if cfg.language == "fr":
            text = ELISION_RE.sub(lambda m: m.group(0)[:-1] + " ", text)
        return text

    def tokens(self, text: str, trace: PreprocessingTrace | None = None) -> list[str]:
        cfg = self.config
        pattern = TOKEN_RE if cfg.remove_punctuation else TOKEN_WITH_PUNCT_RE
        raw_tokens = pattern.findall(self._pre_clean(text))
        if trace is not None:
            trace.add("Tokenisation", len(raw_tokens))
        toks = raw_tokens
        if cfg.remove_numbers:
            toks = [t for t in toks if not t[0].isdigit()]
            if trace is not None:
                trace.add("Sans nombres", len(toks))
        if cfg.remove_stopwords:
            toks = [t for t in toks if t.lower() not in self._stopwords and unidecode(t.lower()) not in self._stopwords]
            if trace is not None:
                trace.add("Sans mots vides", len(toks))
        negations = NEGATIONS.get(cfg.language, frozenset())
        toks = [
            t
            for t in toks
            if len(t) >= cfg.min_token_length or t.lower() in negations or (not t.isalnum() and not cfg.remove_punctuation)
        ]
        if trace is not None:
            trace.add(f"Longueur ≥ {cfg.min_token_length}", len(toks))
        if cfg.strip_accents:
            toks = [unidecode(t) for t in toks]
        if self._stemmer is not None:
            toks = [self._stemmer.stem(t) for t in toks]
            if trace is not None:
                trace.add("Racinisation", len(toks))
        return toks

    def clean(self, text: str) -> str:
        """Texte nettoyé lisible (jetons rejoints par des espaces)."""
        return " ".join(self.tokens(text))

    def word_tokens(self, text: str) -> list[str]:
        """Jetons « mots » uniquement (pour les fréquences), quelle que soit l'option ponctuation."""
        return [t for t in self.tokens(text) if t[0].isalnum()]
