"""Exceptions métier : messages clairs pour l'utilisateur, typées pour le code."""

from __future__ import annotations


class AnalysisError(Exception):
    """Erreur de base de l'application (message affichable à l'utilisateur)."""


class DataLoadError(AnalysisError):
    """Le fichier CSV n'a pas pu être lu ou est vide."""


class TextInputError(AnalysisError):
    """Le texte fourni est vide, trop long ou illisible."""


class ImageLoadError(AnalysisError):
    """Le fichier image est invalide, corrompu ou trop grand."""


class ModelingError(AnalysisError):
    """Les données ne permettent pas d'entraîner un modèle fiable."""
