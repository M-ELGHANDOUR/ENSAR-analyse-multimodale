"""Point d'entrée Streamlit — Analyse multimodale (CSV · Texte · Images).

Lancement :  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from src.config import APP_TITLE, SCHOOL_NAME
from src.ui import theme  # noqa: F401  (enregistre le gabarit Plotly)
from src.ui.components import school_logo, sidebar_footer
from src.ui.navigation import build_pages
from src.ui.theme import inject_css

st.set_page_config(
    page_title=f"{APP_TITLE} · {SCHOOL_NAME}",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": f"Projet de groupe {SCHOOL_NAME} — M.E, L.C, Y.O (science des données)."},
)
inject_css()

logo = school_logo()
if logo is not None:
    st.logo(str(logo), size="large", icon_image=str(logo))

pages, registry = build_pages()
st.session_state["_pages"] = registry
navigation = st.navigation(pages, position="sidebar")
sidebar_footer()
navigation.run()
