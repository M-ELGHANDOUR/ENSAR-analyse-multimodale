"""Équipe, méthodologie et limites."""

from __future__ import annotations

import streamlit as st

from src.config import PROGRAM_NAME, PROJECT_DEADLINE, SCHOOL_NAME, TEAM
from src.ui.components import page_header

STACK = (
    ("Interface", "Streamlit (multipage, cache, session)"),
    ("Données", "pandas, NumPy, SciPy, charset-normalizer"),
    ("Visualisation", "Plotly (gabarit maison validé daltonisme)"),
    ("Apprentissage", "scikit-learn (pipelines, CV, permutation importance, TF-IDF, NMF)"),
    ("Texte", "VADER / VADER-FR, langdetect, stop-words, NLTK Snowball, Pyphen, WordCloud"),
    ("Images", "Pillow, OpenCV (NL-means, SIFT, CLAHE, dnn_superres)"),
    ("Qualité logicielle", "pytest, ruff, GitHub Actions, typage, dataclasses"),
)


def render() -> None:
    page_header("Équipe & méthodologie", f"Projet de groupe — {PROGRAM_NAME}, {SCHOOL_NAME}", ":material/groups:")

    cols = st.columns(len(TEAM), gap="medium")
    for col, member in zip(cols, TEAM, strict=True):
        with col, st.container(border=True):
            st.html(
                f'<div style="display:flex;align-items:center;gap:.9rem">'
                f'<div class="ensar-avatar">{member.initials}</div>'
                f'<div><b style="font-size:1.1rem">{member.initials}</b><br>'
                f'<span class="ensar-muted">{member.role}<br>{SCHOOL_NAME}</span></div></div>'
            )
    st.caption(f"Date limite de rendu : {PROJECT_DEADLINE}.")

    st.markdown("### :material/architecture: Architecture")
    st.code(
        """app.py                     ← point d'entrée (navigation multipage)
src/
├── config.py              ← constantes : équipe, limites, palette
├── core/                  ← logique métier PURE (aucun import Streamlit → testable)
│   ├── tabular/           ← lecture CSV, qualité, stats, filtres, anomalies, modèle
│   ├── text/              ← prétraitement, stats, sentiment, classification, langue
│   └── image/             ← E/S sécurisées, métadonnées, transformations, qualité, authenticité
└── ui/                    ← interface : thème, composants, une vue par page
tests/                     ← tests unitaires (pytest) + test de l'interface (AppTest)""",
        language="text",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### :material/verified: Bonnes pratiques appliquées")
        st.markdown(
            """
- **Séparation logique / interface** : le cœur se teste sans navigateur.
- **Aucune fuite de données** : imputation et encodage *dans* le pipeline scikit-learn.
- **Évaluation honnête** : validation croisée stratifiée + comparaison à un modèle naïf.
- **Traçabilité** : journal des nettoyages, étapes de prétraitement chiffrées.
- **Reproductibilité** : graines fixes, exemples générés par script, versions épinglées.
- **Robustesse** : erreurs lisibles, limites de taille, protection « decompression bomb ».
- **Confidentialité** : exports d'images sans EXIF/GPS, rien n'est stocké côté serveur.
- **Accessibilité** : palette testée pour le daltonisme, libellés en plus des couleurs.
"""
        )
    with c2:
        st.markdown("### :material/warning: Limites assumées")
        st.markdown(
            """
- **Sentiment lexical** : ironie et sarcasme mal détectés ; un modèle supervisé entraîné
  sur *vos* commentaires étiquetés fera mieux.
- **Règles de classification** : rédigées à la main, à enrichir avec le métier ; leur score
  sur l'exemple est optimiste (mêmes auteurs pour les règles et les données).
- **Amélioration d'image** : aucun algorithme ne recrée une information perdue ;
  la super-résolution IA *invente* des détails.
- **Authenticité** : il n'existe pas de détecteur universel ; l'appli fournit des *indices*,
  jamais une preuve.
"""
        )

    st.markdown("### :material/build: Technologies")
    st.dataframe(
        {"Domaine": [s[0] for s in STACK], "Bibliothèques": [s[1] for s in STACK]},
        hide_index=True,
    )
