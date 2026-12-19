"""Thème visuel : gabarit Plotly maison + styles CSS légers.

Règles appliquées (cf. README §Visualisation) : couleurs catégorielles dans un ordre
fixe validé pour le daltonisme, un seul axe Y par graphique, grilles discrètes,
barres fines à coins arrondis, texte toujours dans les encres neutres.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.config import PALETTE as P

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family=FONT, color=P.ink, size=13),
        title=dict(font=dict(size=15, color=P.ink), x=0, xanchor="left", y=0.98, yanchor="top"),
        paper_bgcolor=P.surface,
        plot_bgcolor=P.surface,
        colorway=list(P.categorical),
        xaxis=dict(
            showgrid=False,
            linecolor=P.axis,
            ticks="outside",
            tickcolor=P.axis,
            tickfont=dict(color=P.ink_secondary),
            title=dict(font=dict(color=P.ink_secondary)),
            zeroline=False,
            automargin=True,
        ),
        yaxis=dict(
            gridcolor=P.grid,
            gridwidth=1,
            showline=False,
            zeroline=False,
            tickfont=dict(color=P.ink_secondary),
            title=dict(font=dict(color=P.ink_secondary)),
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=P.ink_secondary),
            title=dict(text=""),
        ),
        margin=dict(l=8, r=8, t=56, b=8),
        hoverlabel=dict(bgcolor=P.surface, bordercolor=P.grid, font=dict(color=P.ink, family=FONT)),
        hovermode="closest",
        bargap=0.3,
        barcornerradius=4,
        coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=12, tickfont=dict(color=P.ink_secondary))),
    ),
    data=dict(
        scatter=[go.Scatter(line=dict(width=2), marker=dict(size=8, line=dict(width=1, color=P.surface)))],
        histogram=[go.Histogram(marker=dict(color=P.categorical[0], line=dict(width=1, color=P.surface)))],
        box=[go.Box(marker=dict(color=P.categorical[0], size=6), line=dict(width=1.5))],
    ),
)
pio.templates["ensar"] = _TEMPLATE
pio.templates.default = "ensar"

DIVERGING_SCALE = [[0.0, P.diverging[0]], [0.5, P.diverging[1]], [1.0, P.diverging[2]]]
SEQUENTIAL_SCALE = [[i / (len(P.sequential) - 1), c] for i, c in enumerate(P.sequential)]

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"], "locale": "fr"}


def show_chart(fig: go.Figure, height: int | None = None, key: str | None = None) -> None:
    """Affiche une figure avec NOTRE gabarit (theme=None évite la surcharge de Streamlit)."""
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key)


CSS = f"""
<style>
:root {{ --ensar-blue: #1b64be; --ensar-ink: {P.ink}; --ensar-muted: {P.ink_secondary}; }}
.block-container, [data-testid="stMainBlockContainer"] {{ padding-top: 3.6rem; max-width: 1280px; }}
.ensar-hero {{ margin-top: .8rem; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
.ensar-hero {{ display:flex; align-items:center; gap:1.25rem; padding:1.2rem 1.4rem; border-radius:14px;
  background: linear-gradient(120deg, #f3f7fd 0%, #ffffff 70%); border:1px solid rgba(11,11,11,.08); }}
.ensar-hero h1 {{ margin:0; font-size:2.0rem; }}
.ensar-hero p {{ margin:.2rem 0 0; color: var(--ensar-muted); }}
.ensar-chip {{ display:inline-flex; align-items:center; gap:.4rem; padding:.18rem .7rem; margin:.15rem .3rem .15rem 0;
  border-radius:999px; background:#eef4fc; color:var(--ensar-blue); font-weight:600; font-size:.85rem; }}
.ensar-avatar {{ width:52px; height:52px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background:var(--ensar-blue); color:#fff; font-weight:700; font-size:1.05rem; letter-spacing:.02em; }}
.ensar-card {{ border:1px solid rgba(11,11,11,.08); border-radius:12px; padding:1rem 1.1rem; height:100%; background:#fff; }}
.ensar-card h4 {{ margin:.1rem 0 .4rem; }}
.ensar-card ul {{ margin:0; padding-left:1.1rem; color:var(--ensar-muted); font-size:.92rem; }}
.ensar-swatch {{ display:inline-block; width:100%; height:44px; border-radius:8px; border:1px solid rgba(11,11,11,.08); }}
.ensar-muted {{ color: var(--ensar-muted); font-size:.9rem; }}
.ensar-footer {{ color: var(--ensar-muted); font-size:.82rem; line-height:1.45; }}
</style>
"""


def inject_css() -> None:
    st.html(CSS)
