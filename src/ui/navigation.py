"""Registre des pages (permet aux vues de créer des liens sans import circulaire)."""

from __future__ import annotations

import streamlit as st

from src.ui.views import about, csv_view, home, image_view, text_view


def build_pages() -> tuple[dict[str, list[st.Page]], dict[str, st.Page]]:
    """Retourne (pages groupées pour st.navigation, registre clé -> page pour st.page_link)."""
    registry = {
        "accueil": st.Page(home.render, title="Accueil", icon=":material/home:", url_path="accueil", default=True),
        "csv": st.Page(csv_view.render, title="Données CSV", icon=":material/table_chart:", url_path="csv"),
        "texte": st.Page(text_view.render, title="Texte & commentaires", icon=":material/article:", url_path="texte"),
        "images": st.Page(image_view.render, title="Images", icon=":material/image:", url_path="images"),
        "equipe": st.Page(about.render, title="Équipe & méthodologie", icon=":material/groups:", url_path="equipe"),
    }
    grouped = {
        "": [registry["accueil"]],
        "Analyses": [registry["csv"], registry["texte"], registry["images"]],
        "Projet": [registry["equipe"]],
    }
    return grouped, registry


def page(key: str) -> st.Page:
    """Objet page pour `st.page_link` (enregistré par app.py à chaque exécution)."""
    return st.session_state["_pages"][key]
