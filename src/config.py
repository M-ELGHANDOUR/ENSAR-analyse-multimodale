"""Configuration centrale de l'application.

Toutes les constantes (équipe, chemins, limites, palette) sont définies ici
pour éviter les « valeurs magiques » dispersées dans le code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Chemins
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = ROOT_DIR / "assets"
SAMPLES_DIR: Path = ROOT_DIR / "data" / "samples"
MODELS_DIR: Path = ROOT_DIR / "models"

# Logo de l'école : déposez le fichier officiel ici (PNG, JPG ou SVG).
LOGO_CANDIDATES: tuple[Path, ...] = (
    ASSETS_DIR / "logo_ensar.png",
    ASSETS_DIR / "logo_ensar.svg",
    ASSETS_DIR / "logo_ensar.jpg",
)


# --------------------------------------------------------------------------- #
# Application & équipe
# --------------------------------------------------------------------------- #
APP_TITLE = "Analyse multimodale"
APP_SUBTITLE = "CSV · Texte · Images"
SCHOOL_NAME = "ENSAR"
PROGRAM_NAME = "Science des données"
PROJECT_DEADLINE = "lundi 7 janvier 2027"


@dataclass(frozen=True, slots=True)
class TeamMember:
    """Membre de l'équipe projet."""

    initials: str
    role: str = "Étudiant·e en science des données"


TEAM: tuple[TeamMember, ...] = (
    TeamMember("M.E"),
    TeamMember("L.C"),
    TeamMember("Y.O"),
)


# --------------------------------------------------------------------------- #
# Limites de sécurité / performance
# --------------------------------------------------------------------------- #
MAX_CSV_MB = 200
MAX_TEXT_CHARS = 2_000_000
MAX_IMAGE_PIXELS = 60_000_000  # protection contre les « decompression bombs »
PREVIEW_MAX_SIDE = 1600  # côté max des aperçus affichés (n'affecte pas les exports)
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Palette (validée daltonisme, cf. README §Visualisation)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class Palette:
    surface: str = "#ffffff"
    page: str = "#f9f9f9"
    ink: str = "#191919"
    ink_secondary: str = "#666666"
    grid: str = "#e7e7e7"
    axis: str = "#c2c2c2"
    # Ordre catégoriel fixe (jamais recyclé) : bleu, orange, aqua, jaune,
    # magenta, vert, violet, rouge.
    categorical: tuple[str, ...] = (
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    )
    # Divergent bleu <-> rouge avec milieu gris neutre.
    diverging: tuple[str, str, str] = ("#ec4647", "#efefef", "#257de0")
    sequential: tuple[str, ...] = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
    # Canaux RGB (validés tous-paires daltonisme : ΔE ≥ 8).
    rgb: tuple[str, str, str] = ("#ec4647", "#008a17", "#257de0")
    good: str = "#0aac23"
    warning: str = "#fbb315"
    critical: str = "#dc3c3d"


PALETTE = Palette()

# Couleurs ordinales des 5 niveaux de sentiment (divergent rouge -> gris -> bleu).
SENTIMENT_COLORS: dict[str, str] = {
    "Critique": "#b42324",
    "Négatif": "#f08a8a",
    "Neutre": "#b5b5b5",
    "Positif": "#84b9f3",
    "Très positif": "#1b64be",
}
