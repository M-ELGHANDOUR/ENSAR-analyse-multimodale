"""Tests d'interface : chaque page s'exécute sans erreur (streamlit.testing.AppTest)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

UI = Path(__file__).resolve().parent / "ui_pages"
SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def _run(page: str, state: dict | None = None) -> AppTest:
    at = AppTest.from_file(str(UI / f"page_{page}.py"), default_timeout=240)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    at.run()
    return at


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    # st.error est utilisé volontairement pour certains verdicts : on vérifie l'absence d'erreurs « inattendues ».
    assert not [e for e in at.error if "inattendue" in str(e.value)]


@pytest.mark.parametrize("page", ["home", "about", "csv_view", "text_view", "image_view"])
def test_pages_render_empty(page):
    _assert_clean(_run(page))


def test_csv_page_with_sample_and_model():
    at = _run("csv_view", {"csv_src": ((SAMPLES / "ventes_exemple.csv").read_bytes(), "ventes_exemple.csv")})
    _assert_clean(at)
    assert len(at.tabs) == 7
    for choice in ["Boîte à moustaches", "Corrélations", "Nuage de points", "Série temporelle"]:
        at.session_state["viz_choice"] = choice
        at.run()
        _assert_clean(at)
    at.session_state["mdl_target"] = "retour_produit"
    at.run()
    next(b for b in at.button if b.label == "Entraîner et évaluer").click().run()
    _assert_clean(at)
    assert any(m.label == "F1 macro" for m in at.metric)


def test_text_page_with_samples():
    batch = {"df": pd.read_csv(SAMPLES / "commentaires_clients.csv"), "name": "commentaires"}
    at = _run("text_view", {"single_text": (SAMPLES / "texte_exemple.txt").read_text(encoding="utf-8"), "batch": batch})
    _assert_clean(at)
    assert any(m.label == "Critiques" for m in at.metric)
    for method in ["Apprentissage supervisé", "Découverte de thèmes"]:
        at.session_state["cls_method"] = method
        at.run()
        _assert_clean(at)


def test_image_page_with_samples():
    images = {n: (SAMPLES / n).read_bytes() for n in ["chat_flou.jpg", "cafe_retouche.jpg"]}
    at = _run("image_view", {"images": images, "img_selected": "chat_flou.jpg"})
    _assert_clean(at)
    next(b for b in at.button if b.label == "Améliorer l'image").click().run()
    _assert_clean(at)
    at.session_state["img_selected"] = "cafe_retouche.jpg"
    at.run()
    _assert_clean(at)
    assert any("retouche" in str(e.value) for e in at.error)  # verdict affiché
