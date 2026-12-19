"""Utilitaires transverses : journalisation, mesure du temps, normalisation."""

from __future__ import annotations

import functools
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from unidecode import unidecode

P = ParamSpec("P")
R = TypeVar("R")

LOGGER_NAME = "ensar_app"


def get_logger(name: str | None = None) -> logging.Logger:
    """Logger configuré une seule fois (idempotent, compatible avec les reruns Streamlit)."""
    root = logging.getLogger(LOGGER_NAME)
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root.getChild(name) if name else root


def timed(func: Callable[P, R]) -> Callable[P, R]:
    """Décorateur : journalise la durée d'exécution d'une fonction coûteuse."""
    logger = get_logger(func.__module__.rsplit(".", 1)[-1])

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            logger.info("%s exécutée en %.0f ms", func.__qualname__, (time.perf_counter() - start) * 1000)

    return wrapper


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'", "\u00b4": "'"})
_SPACES_RE = re.compile(r"[\u00a0\u202f\u2009\t ]+")


def normalize_unicode(text: str) -> str:
    """NFC + apostrophes typographiques unifiées + espaces insécables normalisés."""
    text = unicodedata.normalize("NFC", text).translate(_APOSTROPHES)
    return _SPACES_RE.sub(" ", text)


def fold(text: str) -> str:
    """Forme « pliée » pour les comparaisons : minuscules et sans accents."""
    return unidecode(normalize_unicode(text)).lower()


def human_bytes(n: float) -> str:
    """Taille lisible (o, Ko, Mo, Go)."""
    for unit in ("o", "Ko", "Mo", "Go"):
        if abs(n) < 1024 or unit == "Go":
            return f"{n:,.0f} {unit}".replace(",", " ") if unit == "o" else f"{n:,.1f} {unit}".replace(",", " ")
        n /= 1024
    return f"{n:.1f} Go"
