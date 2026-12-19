"""Script minimal pour tester la vue « image_view » avec streamlit.testing.AppTest."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.ui.navigation import build_pages
from src.ui.views import image_view

st.session_state["_pages"] = build_pages()[1]
image_view.render()
