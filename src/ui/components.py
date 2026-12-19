"""Composants d'interface réutilisables (en-tête, équipe, logo, téléchargements, erreurs)."""

from __future__ import annotations

import functools
import io
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, TypeVar

import pandas as pd
import streamlit as st

from src.config import ASSETS_DIR, LOGO_CANDIDATES, PROGRAM_NAME, SCHOOL_NAME, TEAM
from src.core.exceptions import AnalysisError
from src.core.utils import get_logger

P = ParamSpec("P")
R = TypeVar("R")
logger = get_logger("ui")

PLACEHOLDER_LOGO = ASSETS_DIR / "logo_placeholder.png"


def school_logo() -> Path | None:
    """Logo officiel s'il a été déposé dans assets/, sinon le badge texte provisoire."""
    for candidate in LOGO_CANDIDATES:
        if candidate.exists():
            return candidate
    return PLACEHOLDER_LOGO if PLACEHOLDER_LOGO.exists() else None


def has_official_logo() -> bool:
    return any(c.exists() for c in LOGO_CANDIDATES)


def team_chips_html() -> str:
    return "".join(f'<span class="ensar-chip">{m.initials}</span>' for m in TEAM)


def page_header(title: str, subtitle: str, icon: str = "") -> None:
    st.markdown(f"## {icon} {title}".strip())
    st.caption(subtitle)


def sidebar_footer() -> None:
    with st.sidebar:
        st.html(
            f'<div class="ensar-footer" style="margin-top:.5rem"><b>Équipe projet</b><br>{team_chips_html()}<br>'
            f"Étudiants en {PROGRAM_NAME.lower()} — {SCHOOL_NAME}</div>"
        )


def safe_run(func: Callable[P, R]) -> Callable[P, R | None]:
    """Affiche une erreur lisible au lieu d'une trace Python (et journalise le détail)."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return func(*args, **kwargs)
        except AnalysisError as exc:
            st.error(str(exc), icon=":material/error:")
        except Exception as exc:  # garde-fou UI : l'appli ne doit jamais « planter »
            logger.exception("Erreur inattendue dans %s", func.__qualname__)
            st.error(f"Erreur inattendue : {exc}", icon=":material/bug_report:")
        return None

    return wrapper


def download_csv(df: pd.DataFrame, filename: str, label: str = "Télécharger (CSV)", key: str | None = None) -> None:
    # UTF-8 avec BOM + « ; » : s'ouvre directement dans Excel en français.
    data = df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    st.download_button(
        label, data, file_name=filename, mime="text/csv", icon=":material/download:", key=key, on_click="ignore"
    )


def download_excel(df: pd.DataFrame, filename: str, label: str = "Télécharger (Excel)", key: str | None = None) -> None:
    try:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="données")
        st.download_button(
            label,
            buf.getvalue(),
            file_name=filename,
            icon=":material/table_view:",
            key=key,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            on_click="ignore",
        )
    except ImportError:
        pass


def empty_state(message: str, icon: str = ":material/upload_file:") -> None:
    st.info(message, icon=icon)
