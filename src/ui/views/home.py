"""Page d'accueil."""

from __future__ import annotations

import base64

import streamlit as st

from src.config import APP_SUBTITLE, APP_TITLE, PROGRAM_NAME, SCHOOL_NAME
from src.ui.components import has_official_logo, school_logo, team_chips_html

MODULES = (
    (
        ":material/table_chart:",
        "Données CSV",
        "src/ui/views/csv_view.py",
        "csv",
        [
            "Lecture auto (séparateur, encodage, décimale « , »)",
            "Validation & score qualité, nettoyage traçable",
            "Statistiques, corrélations + p-values, V de Cramér",
            "Filtres, séries temporelles, anomalies",
            "Modèle prédictif évalué (CV + référence naïve)",
        ],
    ),
    (
        ":material/article:",
        "Texte & commentaires",
        "src/ui/views/text_view.py",
        "texte",
        [
            "Nettoyage (casse, ponctuation, mots vides, élisions)",
            "Statistiques, lisibilité, n-grammes, nuage de mots",
            "Sentiment 5 niveaux : Très positif → Critique",
            "Classification : demande, paiement, retour…",
            "Modèle supervisé TF-IDF & découverte de thèmes",
        ],
    ),
    (
        ":material/image:",
        "Images",
        "src/ui/views/image_view.py",
        "images",
        [
            "Métadonnées EXIF, GPS, empreinte SHA-256",
            "Transformations (gris, rotation, resize, filtres…)",
            "Zoom interactif et zoom de région",
            "Détection du flou, débruitage, déconvolution",
            "Authenticité : indices IA / retouche (ELA, clones…)",
        ],
    ),
)


def _logo_html() -> str:
    logo = school_logo()
    if logo is None:
        return ""
    mime = "image/svg+xml" if logo.suffix == ".svg" else f"image/{logo.suffix.lstrip('.').replace('jpg', 'jpeg')}"
    b64 = base64.b64encode(logo.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{b64}" alt="Logo {SCHOOL_NAME}" style="height:76px;width:auto;">'


def render() -> None:
    from src.ui.navigation import page  # import différé : évite l'import circulaire

    st.html(
        f"""
        <div class="ensar-hero">
          {_logo_html()}
          <div>
            <h1>{APP_TITLE}</h1>
            <p>{APP_SUBTITLE} — Projet de groupe, {PROGRAM_NAME.lower()}, {SCHOOL_NAME}</p>
            <div style="margin-top:.5rem">{team_chips_html()}</div>
          </div>
        </div>
        """
    )
    if not has_official_logo():
        st.caption(
            ":material/info: Badge provisoire affiché. Déposez le logo officiel dans "
            "`assets/logo_ensar.png` : il remplacera automatiquement ce badge."
        )

    st.write("")
    cols = st.columns(3, gap="medium")
    for col, (icon, title, _, url, bullets) in zip(cols, MODULES, strict=True):
        with col, st.container(border=True, height="stretch"):
            st.markdown(f"#### {icon} {title}")
            st.markdown("\n".join(f"- {b}" for b in bullets))
            st.page_link(page(url), label=f"Ouvrir « {title} »", icon=":material/arrow_forward:")

    st.write("")
    with st.container(border=True):
        st.markdown("#### :material/rocket_launch: Démarrage rapide")
        c1, c2, c3 = st.columns(3)
        c1.markdown("**1. Choisir un module** dans le menu de gauche.")
        c2.markdown("**2. Importer un fichier** ou cliquer sur *Charger l'exemple* pour une démonstration.")
        c3.markdown("**3. Explorer les onglets** et télécharger les résultats (CSV, Excel, PNG).")
        st.caption(
            "Les fichiers importés restent dans la session du navigateur : rien n'est stocké sur le serveur "
            "après fermeture de l'onglet. Les exports d'images sont nettoyés de leurs métadonnées (EXIF/GPS)."
        )
