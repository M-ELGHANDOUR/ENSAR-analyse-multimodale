"""Détection de langue (déterministe) avec repli sûr pour les textes courts."""

from __future__ import annotations

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # résultats reproductibles

SUPPORTED_LANGUAGES = {"fr": "Français", "en": "Anglais"}


def detect_language(text: str, default: str = "fr", min_words: int = 4, min_prob: float = 0.80) -> str:
    """Code ISO 639-1. Sur un texte trop court ou ambigu, renvoie `default` (langdetect y est peu fiable)."""
    if len(text.split()) < min_words:
        return default
    try:
        best = detect_langs(text)[0]
    except LangDetectException:
        return default
    return best.lang if best.prob >= min_prob else default
