"""Page « Données CSV »."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE, SAMPLES_DIR
from src.core.exceptions import AnalysisError
from src.core.tabular import modeling
from src.core.tabular.filters import CategoryIn, DateRange, NumericRange, RowFilter, TextContains, apply_filters
from src.core.tabular.loader import CSVFormat, LoadResult, column_kinds, load_csv
from src.core.tabular.outliers import iqr_outliers, isolation_forest_scores, outlier_summary, zscore_outliers
from src.core.tabular.quality import (
    Severity,
    build_quality_report,
    drop_duplicates,
    drop_rows_with_missing,
    drop_sparse_columns,
    impute_missing,
    normalize_text_columns,
    run_cleaning,
    winsorize_outliers,
)
from src.core.tabular.stats import (
    categorical_summary,
    correlation_matrix,
    cramers_v_matrix,
    group_aggregate,
    numeric_summary,
    resample_time_series,
    top_correlations,
)
from src.core.utils import human_bytes
from src.ui.components import download_csv, download_excel, empty_state, page_header, safe_run
from src.ui.theme import DIVERGING_SCALE, SEQUENTIAL_SCALE, show_chart

SAMPLE_FILE = SAMPLES_DIR / "ventes_exemple.csv"
SEP_OPTIONS = {"Point-virgule ;": ";", "Virgule ,": ",", "Tabulation": "\t", "Barre |": "|"}
FREQ_OPTIONS = {"Jour": "D", "Semaine": "W-MON", "Mois": "MS", "Trimestre": "QS"}
AGG_OPTIONS = {"Somme": "sum", "Moyenne": "mean", "Médiane": "median", "Effectif": "count", "Max": "max", "Min": "min"}
C1, C2 = PALETTE.categorical[0], PALETTE.categorical[1]


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Lecture et typage du fichier…", max_entries=8)
def _load(raw: bytes, fmt: CSVFormat | None) -> LoadResult:
    return load_csv(raw, fmt)


def _source_panel() -> tuple[bytes, str] | None:
    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        uploaded = c1.file_uploader(
            "Importer un fichier CSV",
            type=["csv", "tsv", "txt"],
            key="csv_uploader",
            help="Séparateur, encodage et décimale sont détectés automatiquement.",
        )
        if c2.button("Charger l'exemple (ventes)", icon=":material/dataset:", width="stretch"):
            st.session_state["csv_src"] = (SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name)
        if uploaded is not None:
            st.session_state["csv_src"] = (uploaded.getvalue(), uploaded.name)
        if c2.button("Vider", icon=":material/delete:", width="stretch", disabled="csv_src" not in st.session_state):
            for k in ("csv_src", "csv_clean", "csv_model"):
                st.session_state.pop(k, None)
            st.rerun()
    return st.session_state.get("csv_src")


def _format_options() -> CSVFormat | None:
    with st.expander("Options de lecture", icon=":material/tune:"):
        auto = st.toggle("Détection automatique", value=True)
        if auto:
            return None
        c1, c2, c3 = st.columns(3)
        sep = SEP_OPTIONS[c1.selectbox("Séparateur", list(SEP_OPTIONS))]
        encoding = c2.selectbox("Encodage", ["utf-8", "utf-8-sig", "cp1252", "latin-1"])
        decimal = c3.selectbox("Décimale", [",", "."])
        return CSVFormat(encoding=encoding, sep=sep, decimal=decimal)


# --------------------------------------------------------------------------- #
# Filtres
# --------------------------------------------------------------------------- #
def _filters(df: pd.DataFrame) -> list[RowFilter]:
    kinds = column_kinds(df)
    filters: list[RowFilter] = []
    with st.expander("Filtres interactifs (numériques, catégoriels, dates, texte)", icon=":material/filter_alt:"):
        cols = st.multiselect(
            "Colonnes à filtrer", list(df.columns), key="csv_filter_cols", placeholder="Choisissez une ou plusieurs colonnes"
        )
        for col in cols:
            s = df[col]
            key = f"flt_{col}"
            if col in kinds["numeric"]:
                lo, hi = float(np.nanmin(s.astype(float))), float(np.nanmax(s.astype(float)))
                if lo == hi:
                    st.caption(f"{col} : valeur unique ({lo:g}).")
                    continue
                v = st.slider(col, lo, hi, (lo, hi), key=key)
                if v != (lo, hi):
                    filters.append(NumericRange(col, v[0], v[1]))
            elif col in kinds["datetime"]:
                dmin, dmax = s.min().date(), s.max().date()
                v = st.date_input(col, (dmin, dmax), min_value=dmin, max_value=dmax, key=key, format="DD/MM/YYYY")
                if isinstance(v, tuple) and len(v) == 2 and v != (dmin, dmax):
                    filters.append(DateRange(col, v[0], v[1]))
            elif col in kinds["categorical"] or col in kinds["boolean"]:
                options = sorted(s.dropna().astype(str).unique().tolist())
                v = st.multiselect(col, options, default=options, key=key)
                if set(v) != set(options):
                    filters.append(CategoryIn(col, tuple(v)))
            else:
                v = st.text_input(f"{col} contient…", key=key)
                if v:
                    filters.append(TextContains(col, v))
    return filters


# --------------------------------------------------------------------------- #
# Onglets
# --------------------------------------------------------------------------- #
def _tab_overview(df: pd.DataFrame, result: LoadResult) -> None:
    kinds = column_kinds(df)
    m = st.columns(6)
    m[0].metric("Lignes", f"{len(df):,}".replace(",", " "))
    m[1].metric("Colonnes", df.shape[1])
    m[2].metric("Numériques", len(kinds["numeric"]))
    m[3].metric("Catégorielles", len(kinds["categorical"]) + len(kinds["boolean"]))
    m[4].metric("Dates", len(kinds["datetime"]))
    m[5].metric("Mémoire", human_bytes(df.memory_usage(deep=True).sum()))
    date_cfg = {c: st.column_config.DatetimeColumn(format="DD/MM/YYYY") for c in kinds["datetime"]}
    st.dataframe(df.head(1000), height=380, column_config=date_cfg)
    if len(df) > 1000:
        st.caption("Aperçu limité aux 1 000 premières lignes ; les analyses portent sur toutes les lignes.")
    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        download_csv(df, "donnees_filtrees.csv", key="dl_csv_filtered")
    with c2:
        download_excel(df, "donnees_filtrees.xlsx", key="dl_xlsx_filtered")
    if result.conversions:
        with st.expander(
            f"Types détectés automatiquement ({len(result.conversions)} conversions)", icon=":material/category:"
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"colonne": c.column, "de": c.from_type, "vers": c.to_type, "taux de conversion": c.success_rate}
                        for c in result.conversions
                    ]
                ),
                hide_index=True,
                column_config={
                    "taux de conversion": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)
                },
            )


def _tab_quality(raw_df: pd.DataFrame, src_key: str) -> None:
    report = build_quality_report(raw_df)
    c = st.columns(4)
    c[0].metric("Score qualité", f"{report.score:.0f}/100", help="50 % complétude, 25 % unicité, 25 % cohérence des types.")
    c[1].metric("Complétude", f"{report.completeness:.1%}", help=f"{report.n_missing} cellule(s) manquante(s)")
    c[2].metric("Unicité", f"{report.uniqueness:.1%}", help=f"{report.n_duplicates} doublon(s)")
    c[3].metric("Cohérence des types", f"{report.consistency:.1%}")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("##### Problèmes détectés")
        if not report.issues:
            st.success("Aucun problème détecté.", icon=":material/check_circle:")
        icons = {
            Severity.CRITICAL: ":material/error:",
            Severity.WARNING: ":material/warning:",
            Severity.INFO: ":material/info:",
        }
        for issue in report.issues:
            where = f"**{issue.column}** — " if issue.column else ""
            st.markdown(f"{icons[issue.severity]} `{issue.severity.value}` {where}{issue.message}")
    with right:
        missing = report.columns[report.columns["manquants"] > 0].sort_values("manquants_%")
        if missing.empty:
            st.markdown("##### Valeurs manquantes")
            st.caption("Aucune valeur manquante.")
        else:
            fig = go.Figure(
                go.Bar(
                    x=missing["manquants_%"],
                    y=missing["colonne"],
                    orientation="h",
                    marker_color=C1,
                    hovertemplate="%{y} : %{x:.1f} %<extra></extra>",
                    text=[f"{v:.1f} %" for v in missing["manquants_%"]],
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Valeurs manquantes par colonne (%)",
                xaxis_title="% de lignes",
                yaxis_title=None,
                xaxis_range=[0, missing["manquants_%"].max() * 1.25],
            )
            show_chart(fig, height=max(220, 40 * len(missing) + 90))

    st.markdown("##### Détail par colonne")
    st.dataframe(
        report.columns,
        hide_index=True,
        column_config={
            "manquants_%": st.column_config.ProgressColumn("manquants %", format="%.1f %%", min_value=0, max_value=100)
        },
    )
    if report.n_duplicates:
        with st.expander(f"Voir les {report.n_duplicates} doublon(s)"):
            st.dataframe(raw_df[raw_df.duplicated(keep=False)].sort_values(list(raw_df.columns[:2])).head(200))

    st.markdown("##### :material/cleaning_services: Nettoyage")
    with st.form("cleaning_form", border=True):
        c1, c2, c3 = st.columns(3)
        dedup = c1.checkbox("Supprimer les doublons", value=report.n_duplicates > 0)
        norm = c1.checkbox("Harmoniser le texte (espaces, casse)", value=True)
        sparse = c2.checkbox("Supprimer les colonnes très incomplètes")
        sparse_thr = c2.slider("Seuil de manquants", 0.3, 0.95, 0.6, 0.05, disabled=False)
        impute = c3.checkbox("Imputer les valeurs manquantes", value=report.n_missing > 0)
        num_strategy = c3.selectbox(
            "Numérique", ["median", "mean"], format_func={"median": "Médiane", "mean": "Moyenne"}.get
        )
        cat_strategy = c3.selectbox(
            "Catégoriel", ["mode", "constant"], format_func={"mode": "Mode", "constant": "« Inconnu »"}.get
        )
        cap = c1.checkbox("Plafonner les valeurs extrêmes (IQR × 1,5)")
        drop_rows = c2.checkbox("Supprimer les lignes encore incomplètes")
        st.caption(
            "Pour un modèle prédictif, préférez laisser l'imputation au pipeline (onglet Modèle) : "
            "elle y est apprise sur le seul jeu d'entraînement."
        )
        submitted = st.form_submit_button("Appliquer le nettoyage", icon=":material/auto_fix_high:", type="primary")
    if submitted:
        steps = [
            s
            for flag, s in (
                (dedup, drop_duplicates),
                (norm, normalize_text_columns),
                (sparse, drop_sparse_columns(sparse_thr)),
                (impute, impute_missing(num_strategy, cat_strategy)),
                (cap, winsorize_outliers(1.5)),
                (drop_rows, drop_rows_with_missing),
            )
            if flag
        ]
        cleaned, log = run_cleaning(raw_df, steps)
        st.session_state["csv_clean"] = (src_key, cleaned, log.steps)
    state = st.session_state.get("csv_clean")
    if state and state[0] == src_key:
        _, cleaned, steps = state
        st.success(
            "Jeu nettoyé disponible : activez « Utiliser les données nettoyées » en haut de page.",
            icon=":material/task_alt:",
        )
        st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
        c1, c2, c3 = st.columns([1, 1, 3])
        with c1:
            download_csv(cleaned, "donnees_nettoyees.csv", key="dl_clean_csv")
        with c2:
            download_excel(cleaned, "donnees_nettoyees.xlsx", key="dl_clean_xlsx")


def _tab_stats(df: pd.DataFrame) -> None:
    kinds = column_kinds(df)
    if kinds["numeric"]:
        st.markdown("##### Variables numériques")
        st.dataframe(numeric_summary(df, kinds["numeric"]).style.format(precision=2, thousands=" ", decimal=","))
        st.caption(
            "CV = coefficient de variation ; asymétrie > 1 ou < −1 : distribution déséquilibrée ; "
            "aplatissement > 3 : queues épaisses (valeurs extrêmes)."
        )
    cats = kinds["categorical"] + kinds["boolean"]
    if cats:
        st.markdown("##### Variables catégorielles")
        st.dataframe(categorical_summary(df, cats).style.format(precision=2))
        col = st.selectbox("Répartition de", cats, key="stats_cat")
        vc = df[col].astype("string").fillna("(manquant)").value_counts()
        if len(vc) > 15:
            vc = pd.concat([vc.head(14), pd.Series({"Autres": vc.iloc[14:].sum()})])
        vc = vc.sort_values()
        fig = go.Figure(
            go.Bar(
                x=vc.values,
                y=vc.index.astype(str),
                orientation="h",
                marker_color=C1,
                hovertemplate="%{y} : %{x}<extra></extra>",
            )
        )
        fig.update_layout(title=f"Effectifs — {col}", xaxis_title="Nombre de lignes", yaxis_title=None)
        show_chart(fig, height=max(240, 28 * len(vc) + 100))
    if kinds["datetime"]:
        st.markdown("##### Dates")
        st.dataframe(
            pd.DataFrame(
                {
                    c: {
                        "min": df[c].min(),
                        "max": df[c].max(),
                        "étendue (jours)": (df[c].max() - df[c].min()).days,
                        "manquantes": int(df[c].isna().sum()),
                    }
                    for c in kinds["datetime"]
                }
            ).T
        )


def _category_colors(values: list[str]) -> dict[str, str]:
    """Couleur attachée à la modalité (ordre alphabétique stable), jamais au rang."""
    ordered = sorted(v for v in values if v != "Autres")
    mapping = {v: PALETTE.categorical[i] for i, v in enumerate(ordered[:7])}
    mapping["Autres"] = "#9c9c9c"
    return mapping


def _tab_viz(df: pd.DataFrame) -> None:
    kinds = column_kinds(df)
    nums, cats, dates = kinds["numeric"], kinds["categorical"] + kinds["boolean"], kinds["datetime"]
    choice = st.segmented_control(
        "Graphique",
        ["Histogramme", "Boîte à moustaches", "Corrélations", "Nuage de points", "Série temporelle"],
        default="Histogramme",
        key="viz_choice",
    )
    if choice in ("Histogramme", "Boîte à moustaches", "Corrélations", "Nuage de points") and not nums:
        empty_state("Aucune variable numérique.", ":material/info:")
        return

    if choice == "Histogramme":
        c1, c2, c3 = st.columns([2, 2, 1])
        col = c1.selectbox("Variable", nums, key="hist_col")
        bins = c2.slider("Nombre de classes", 5, 120, 30, key="hist_bins")
        log_x = c3.toggle("Échelle log", key="hist_log", help="Utile pour les montants très asymétriques.")
        x = df[col].dropna().astype(float)
        if log_x:
            x = x[x > 0]
        fig = go.Figure(go.Histogram(x=x, nbinsx=bins, hovertemplate="%{x}<br>%{y} ligne(s)<extra></extra>"))
        for value, name, dash, pos in (
            (x.mean(), "moyenne", "solid", "top right"),
            (x.median(), "médiane", "dot", "top left"),
        ):
            fig.add_vline(
                x=value,
                line_width=1.5,
                line_color=PALETTE.ink_secondary,
                line_dash=dash,
                annotation_text=f"{name} {value:,.2f}".replace(",", " "),
                annotation_position=pos,
                annotation_font_color=PALETTE.ink_secondary,
            )
        fig.update_layout(title=f"Distribution de {col}", xaxis_title=col, yaxis_title="Effectif", bargap=0.05)
        if log_x:
            fig.update_xaxes(type="log")
        show_chart(fig, height=420)

    elif choice == "Boîte à moustaches":
        c1, c2 = st.columns(2)
        col = c1.selectbox("Variable", nums, key="box_col")
        by = c2.selectbox("Grouper par", ["(aucun)", *cats], key="box_by")
        fig = go.Figure()
        if by == "(aucun)":
            fig.add_trace(go.Box(y=df[col], name=col, boxpoints="outliers", boxmean=True))
        else:
            groups = df[by].astype("string").fillna("(manquant)")
            top = groups.value_counts().head(15).index
            for g in sorted(top):
                fig.add_trace(
                    go.Box(
                        y=df.loc[groups == g, col],
                        name=str(g),
                        boxpoints="outliers",
                        boxmean=True,
                        marker_color=C1,
                        line_color=C1,
                        showlegend=False,
                    )
                )
        fig.update_layout(title=f"{col}" + ("" if by == "(aucun)" else f" par {by}"), yaxis_title=col)
        show_chart(fig, height=440)
        st.caption("Boîte = Q1–Q3, trait = médiane, pointillé = moyenne, points = valeurs hors 1,5 × IQR.")

    elif choice == "Corrélations":
        c1, c2 = st.columns([1, 3])
        method = c1.radio(
            "Méthode",
            ["pearson", "spearman", "kendall"],
            key="corr_method",
            format_func={"pearson": "Pearson (linéaire)", "spearman": "Spearman (rangs)", "kendall": "Kendall (rangs)"}.get,
        )
        sel = c2.multiselect("Variables", nums, default=nums[:12], key="corr_cols")
        if len(sel) < 2:
            st.info("Choisissez au moins deux variables.")
            return
        corr = correlation_matrix(df, sel, method)
        text = np.vectorize(lambda v: f"{v:.2f}".replace("-0.00", "0.00"))(corr.values) if len(sel) <= 12 else None
        fig = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=sel,
                y=sel,
                zmin=-1,
                zmax=1,
                zmid=0,
                colorscale=DIVERGING_SCALE,
                text=text,
                texttemplate="%{text}" if text is not None else None,
                hovertemplate="%{y} × %{x}<br>r = %{z:.3f}<extra></extra>",
                xgap=2,
                ygap=2,
            )
        )
        fig.update_layout(title=f"Matrice de corrélation ({method})", yaxis_autorange="reversed")
        show_chart(fig, height=max(380, 38 * len(sel) + 140))
        st.markdown("##### Paires les plus corrélées")
        st.dataframe(top_correlations(corr, df, method).style.format({"r": "{:.3f}", "p_value": "{:.2e}"}), hide_index=True)
        st.caption(
            "p-value < 0,05 : corrélation statistiquement significative (≠ causalité). "
            "Spearman est plus robuste aux valeurs extrêmes."
        )
        if len(cats) >= 2:
            st.markdown("##### Associations entre variables catégorielles (V de Cramér)")
            cv = cramers_v_matrix(df, cats[:12])
            fig2 = go.Figure(
                go.Heatmap(
                    z=cv.values,
                    x=cv.columns,
                    y=cv.index,
                    zmin=0,
                    zmax=1,
                    colorscale=SEQUENTIAL_SCALE,
                    text=cv.round(2).astype(str).values,
                    texttemplate="%{text}",
                    xgap=2,
                    ygap=2,
                    hovertemplate="%{y} × %{x}<br>V = %{z:.2f}<extra></extra>",
                )
            )
            fig2.update_layout(title="V de Cramér (0 = indépendance, 1 = association parfaite)", yaxis_autorange="reversed")
            show_chart(fig2, height=max(320, 38 * len(cv) + 140))

    elif choice == "Nuage de points":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("Axe X", nums, key="sc_x")
        y = c2.selectbox("Axe Y", nums, index=min(1, len(nums) - 1), key="sc_y")
        color = c3.selectbox("Couleur", ["(aucune)", *cats], key="sc_color")
        data = df[[x, y] + ([color] if color != "(aucune)" else [])].dropna()
        if len(data) > 5000:
            data = data.sample(5000, random_state=0)
            st.caption("Échantillon aléatoire de 5 000 points affiché.")
        fig = go.Figure()
        if color == "(aucune)":
            fig.add_trace(
                go.Scatter(x=data[x], y=data[y], mode="markers", marker=dict(color=C1, size=8, opacity=0.7), name="données")
            )
        else:
            groups = data[color].astype(str)
            top = groups.value_counts().head(7).index
            groups = groups.where(groups.isin(top), "Autres")
            colors = _category_colors(groups.unique().tolist())
            for g in sorted(groups.unique(), key=lambda v: (v == "Autres", v)):
                part = data[groups == g]
                fig.add_trace(
                    go.Scatter(
                        x=part[x], y=part[y], mode="markers", name=g, marker=dict(color=colors[g], size=8, opacity=0.75)
                    )
                )
        if len(data) > 2:
            xs, ys = data[x].astype(float), data[y].astype(float)
            slope, intercept = np.polyfit(xs, ys, 1)
            r2 = np.corrcoef(xs, ys)[0, 1] ** 2
            grid = np.linspace(xs.min(), xs.max(), 50)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=slope * grid + intercept,
                    mode="lines",
                    name=f"tendance (R² = {r2:.2f})",
                    line=dict(color=PALETTE.ink, width=2),
                    hoverinfo="skip",
                )
            )
        fig.update_layout(title=f"{y} en fonction de {x}", xaxis_title=x, yaxis_title=y)
        show_chart(fig, height=460)

    elif choice == "Série temporelle":
        if not dates:
            empty_state("Aucune colonne de date détectée.", ":material/info:")
            return
        c1, c2, c3, c4 = st.columns(4)
        dcol = c1.selectbox("Date", dates, key="ts_date")
        agg_label = c3.selectbox("Agrégation", list(AGG_OPTIONS), key="ts_agg")
        measure = c2.selectbox("Mesure", nums, key="ts_measure", disabled=AGG_OPTIONS[agg_label] == "count")
        freq_label = c4.selectbox("Pas de temps", list(FREQ_OPTIONS), index=2, key="ts_freq")
        ts = resample_time_series(df, dcol, measure if nums else None, FREQ_OPTIONS[freq_label], AGG_OPTIONS[agg_label])
        value_col = ts.columns[1]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=ts[dcol],
                y=ts[value_col],
                mode="lines+markers",
                name=f"{agg_label.lower()} par {freq_label.lower()}",
                line=dict(color=C1),
                marker=dict(size=8),
            )
        )
        fig.add_trace(
            go.Scatter(x=ts[dcol], y=ts["moyenne_mobile"], mode="lines", name="moyenne mobile", line=dict(color=C2, width=2))
        )
        fig.update_layout(
            title=f"Évolution — {agg_label.lower()} de {value_col}",
            hovermode="x unified",
            xaxis_tickformat="%d/%m/%y",
            xaxis_title=None,
            yaxis_title=value_col,
        )
        show_chart(fig, height=430)
        download_csv(ts, "serie_temporelle.csv", key="dl_ts")


def _tab_cross(df: pd.DataFrame) -> None:
    kinds = column_kinds(df)
    dims = kinds["categorical"] + kinds["boolean"]
    if not dims:
        empty_state("Aucune variable catégorielle pour grouper.", ":material/info:")
        return
    c1, c2, c3 = st.columns(3)
    by = c1.multiselect("Grouper par (1 ou 2)", dims, default=dims[:1], max_selections=2, key="cross_by")
    agg_label = c2.selectbox("Agrégation", list(AGG_OPTIONS), key="cross_agg")
    measure = c3.selectbox(
        "Mesure",
        kinds["numeric"] or ["(aucune)"],
        key="cross_measure",
        disabled=AGG_OPTIONS[agg_label] == "count" or not kinds["numeric"],
    )
    if not by:
        return
    agg = AGG_OPTIONS[agg_label]
    table = group_aggregate(df, by, None if measure == "(aucune)" else measure, agg)
    value = table.columns[-1]
    if len(by) == 1:
        t = table.sort_values(value)
        t[by[0]] = t[by[0]].astype("string").fillna("(manquant)")
        fig = go.Figure(
            go.Bar(x=t[value], y=t[by[0]], orientation="h", marker_color=C1, hovertemplate="%{y} : %{x:,.2f}<extra></extra>")
        )
        fig.update_layout(title=f"{value} par {by[0]}", xaxis_title=value, yaxis_title=None)
        show_chart(fig, height=max(260, 30 * len(t) + 110))
    else:
        pivot = table.pivot_table(index=by[0], columns=by[1], values=value, observed=True)
        fig = go.Figure(
            go.Heatmap(
                z=pivot.values,
                x=pivot.columns.astype(str),
                y=pivot.index.astype(str),
                colorscale=SEQUENTIAL_SCALE,
                xgap=2,
                ygap=2,
                text=np.round(pivot.values, 1),
                texttemplate="%{text}" if pivot.size <= 120 else None,
                hovertemplate=f"{by[0]} = %{{y}}<br>{by[1]} = %{{x}}<br>{value} = %{{z:,.2f}}<extra></extra>",
            )
        )
        fig.update_layout(title=f"{value} : {by[0]} × {by[1]}", yaxis_autorange="reversed")
        show_chart(fig, height=max(320, 34 * len(pivot) + 140))
    st.dataframe(table, hide_index=True)
    download_csv(table, "analyse_croisee.csv", key="dl_cross")


def _tab_outliers(df: pd.DataFrame) -> None:
    nums = column_kinds(df)["numeric"]
    if not nums:
        empty_state("Aucune variable numérique.", ":material/info:")
        return
    method = st.radio(
        "Méthode",
        ["iqr", "zscore", "iforest"],
        horizontal=True,
        key="out_method",
        format_func={
            "iqr": "IQR (Tukey)",
            "zscore": "z-score robuste (médiane/MAD)",
            "iforest": "Isolation Forest (multivarié)",
        }.get,
    )
    if method in ("iqr", "zscore"):
        c1, c2 = st.columns([2, 1])
        cols = c1.multiselect("Variables", nums, default=nums, key="out_cols")
        param = c2.slider(
            "k (IQR)" if method == "iqr" else "Seuil |z|",
            1.0,
            6.0,
            1.5 if method == "iqr" else 3.5,
            0.5,
            key=f"out_param_{method}",
        )
        if not cols:
            return
        kwargs = {"k": param} if method == "iqr" else {"threshold": param}
        st.dataframe(outlier_summary(df, cols, method, **kwargs), hide_index=True)
        col = st.selectbox("Visualiser", cols, key="out_view")
        mask = iqr_outliers(df[col], param) if method == "iqr" else zscore_outliers(df[col], param)
        fig = go.Figure()
        jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(df))
        for flag, name, color in ((False, "normal", C1), (True, "anomalie", C2)):
            part = df[mask == flag]
            fig.add_trace(
                go.Scatter(
                    x=part[col],
                    y=jitter[(mask == flag).to_numpy()],
                    mode="markers",
                    name=name,
                    marker=dict(color=color, size=8, opacity=0.7),
                    hovertemplate=f"{col} = %{{x}}<extra>{name}</extra>",
                )
            )
        fig.update_layout(
            title=f"{col} : {int(mask.sum())} anomalie(s)", xaxis_title=col, yaxis=dict(visible=False, range=[-1, 1])
        )
        show_chart(fig, height=300)
        flagged = df[mask]
    else:
        c1, c2 = st.columns([2, 1])
        cols = c1.multiselect("Variables", nums, default=nums, key="if_cols")
        contamination = c2.slider("Part attendue d'anomalies", 0.01, 0.2, 0.05, 0.01, key="if_cont")
        if len(cols) < 1:
            return
        is_out, score = isolation_forest_scores(df, cols, contamination)
        flagged = df.assign(score_anomalie=score.round(3))[is_out].sort_values("score_anomalie", ascending=False)
        st.metric("Observations atypiques", f"{int(is_out.sum())} / {len(df)}")
        if len(cols) >= 2:
            a, b = cols[0], cols[1]
            fig = go.Figure()
            for flag, name, color in ((False, "normal", C1), (True, "anomalie", C2)):
                part = df[is_out == flag]
                fig.add_trace(
                    go.Scatter(
                        x=part[a], y=part[b], mode="markers", name=name, marker=dict(color=color, size=8, opacity=0.75)
                    )
                )
            fig.update_layout(title=f"Isolation Forest — projection {a} × {b}", xaxis_title=a, yaxis_title=b)
            show_chart(fig, height=430)
    st.markdown(f"##### Lignes signalées ({len(flagged)})")
    st.dataframe(flagged.head(500))
    download_csv(flagged, "anomalies.csv", key="dl_outliers")


@st.cache_data(show_spinner="Entraînement et validation croisée…", max_entries=6)
def _train(
    df: pd.DataFrame, target: str, features: tuple[str, ...], model_name: str, test_size: float, log_target: bool
) -> modeling.ModelReport:
    return modeling.train_and_evaluate(df, target, list(features), model_name, test_size, log_target)


def _tab_model(df: pd.DataFrame) -> None:
    kinds = column_kinds(df)
    candidates = [c for c in df.columns if c not in kinds["text"]]
    if len(candidates) < 2:
        empty_state("Pas assez de colonnes exploitables.", ":material/info:")
        return
    c1, c2 = st.columns([1, 2])
    target = c1.selectbox("Variable à prédire (cible)", candidates, index=len(candidates) - 1, key="mdl_target")
    task = modeling.detect_task(df[target])
    c1.caption(f"Tâche détectée : **{'classification' if task == 'classification' else 'régression'}**")
    default_feats = [c for c in candidates if c != target]
    feats = c2.multiselect("Variables explicatives", default_feats, default=default_feats, key="mdl_feats")
    c3, c4, c5 = st.columns(3)
    names = list(modeling.CLASSIFIERS if task == "classification" else modeling.REGRESSORS)
    model_name = c3.selectbox("Modèle", names, index=1, key="mdl_name")
    test_size = c4.slider("Part du jeu de test", 0.1, 0.4, 0.2, 0.05, key="mdl_test")
    log_target = c5.toggle(
        "Cible en log(1+y)",
        key="mdl_log",
        disabled=task != "regression",
        help="Recommandé pour une cible positive très asymétrique (montants, prix).",
    )
    if not st.button("Entraîner et évaluer", type="primary", icon=":material/model_training:", disabled=not feats):
        if "csv_model" not in st.session_state:
            st.caption(
                "Le modèle est évalué en validation croisée sur l'entraînement, puis sur un jeu de test jamais vu, "
                "et comparé à un modèle naïf (classe majoritaire / moyenne)."
            )
            return
    else:
        st.session_state["csv_model"] = safe_run(_train)(df, target, tuple(feats), model_name, test_size, log_target)
    rep: modeling.ModelReport | None = st.session_state.get("csv_model")
    if rep is None:
        return

    st.markdown(f"##### Résultats — {rep.model_name} ({rep.n_train} entraînement / {rep.n_test} test)")
    metric_names = {
        "accuracy": "Exactitude",
        "balanced_accuracy": "Exactitude équilibrée",
        "f1_macro": "F1 macro",
        "r2": "R²",
        "mae": "MAE",
        "rmse": "RMSE",
    }
    higher_better = {"accuracy", "balanced_accuracy", "f1_macro", "r2"}
    cols = st.columns(len(rep.test_metrics))
    for col, (k, v) in zip(cols, rep.test_metrics.items(), strict=True):
        base = rep.baseline_metrics[k]
        delta = v - base
        col.metric(
            metric_names[k], f"{v:.3f}", f"{delta:+.3f} vs naïf", delta_color="normal" if k in higher_better else "inverse"
        )
    cv = rep.cv_scores.agg(["mean", "std"]).T.rename(columns={"mean": "moyenne CV", "std": "écart-type CV"})
    cv.index = [metric_names.get(i, i) for i in cv.index]
    st.dataframe(cv.style.format("{:.3f}"))
    key_metric = "balanced_accuracy" if rep.task == "classification" else "r2"
    if rep.test_metrics[key_metric] <= rep.baseline_metrics[key_metric] + 0.02:
        st.warning(
            "Le modèle ne fait pas mieux que la référence naïve : les variables choisies "
            "n'expliquent pas (ou peu) la cible.",
            icon=":material/warning:",
        )
    if rep.dropped_columns:
        st.caption(f"Colonnes ignorées (texte libre / identifiants) : {', '.join(rep.dropped_columns)}.")

    left, right = st.columns(2, gap="large")
    with left:
        imp = rep.importances.head(15).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=imp["importance"],
                y=imp["variable"],
                orientation="h",
                marker_color=C1,
                error_x=dict(type="data", array=imp["écart-type"], color=PALETTE.ink_secondary, thickness=1),
                hovertemplate="%{y} : %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Importance par permutation (jeu de test)", xaxis_title="Baisse du score si mélangée", yaxis_title=None
        )
        show_chart(fig, height=max(300, 28 * len(imp) + 110))
    with right:
        if rep.confusion is not None:
            cm = rep.confusion
            fig = go.Figure(
                go.Heatmap(
                    z=cm.values,
                    x=cm.columns,
                    y=cm.index,
                    colorscale=SEQUENTIAL_SCALE,
                    xgap=2,
                    ygap=2,
                    text=cm.values,
                    texttemplate="%{text}",
                    hovertemplate="réel %{y} → prédit %{x} : %{z}<extra></extra>",
                )
            )
            fig.update_layout(
                title="Matrice de confusion (test)", xaxis_title="Prédit", yaxis_title="Réel", yaxis_autorange="reversed"
            )
            show_chart(fig, height=380)
        else:
            p = rep.predictions
            lo, hi = float(min(p.min())), float(max(p.max()))
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=p["réel"], y=p["prédit"], mode="markers", name="test", marker=dict(color=C1, size=8, opacity=0.7)
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[lo, hi],
                    y=[lo, hi],
                    mode="lines",
                    name="prédiction parfaite",
                    line=dict(color=PALETTE.ink_secondary, width=1.5),
                )
            )
            fig.update_layout(title="Prédit vs réel (test)", xaxis_title="Réel", yaxis_title="Prédit")
            show_chart(fig, height=380)
    download_csv(rep.predictions.reset_index(names="index_ligne"), "predictions_test.csv", key="dl_pred")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render() -> None:
    page_header(
        "Analyse de fichiers CSV",
        "Import, validation, statistiques, visualisations, filtres et modélisation.",
        ":material/table_chart:",
    )
    src = _source_panel()
    fmt = _format_options()
    if src is None:
        empty_state(
            "Importez un fichier CSV ou chargez l'exemple de ventes (format Excel français, avec défauts "
            "volontaires : doublons, valeurs manquantes, casse incohérente, valeurs extrêmes)."
        )
        return
    raw, name = src
    try:
        result = _load(raw, fmt)
    except AnalysisError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    src_key = hashlib.sha1(raw).hexdigest()
    st.caption(f":material/description: **{name}** — {result.fmt.describe()}")

    clean_state = st.session_state.get("csv_clean")
    has_clean = bool(clean_state and clean_state[0] == src_key)
    use_clean = st.toggle(
        "Utiliser les données nettoyées",
        value=has_clean,
        disabled=not has_clean,
        key="use_clean",
        help="Disponible après l'étape « Nettoyage » de l'onglet Qualité.",
    )
    base_df = clean_state[1] if (has_clean and use_clean) else result.df
    filters = _filters(base_df)
    df = apply_filters(base_df, filters)
    if filters:
        st.caption(
            f":material/filter_alt: {len(df):,} ligne(s) sur {len(base_df):,} — ".replace(",", " ")
            + " · ".join(f.describe() for f in filters)
        )
    if df.empty:
        st.warning("Aucune ligne ne correspond aux filtres.", icon=":material/filter_alt_off:")
        return

    tabs = st.tabs(
        [
            "Aperçu",
            "Qualité & nettoyage",
            "Statistiques",
            "Visualisations",
            "Analyse croisée",
            "Anomalies",
            "Modèle prédictif",
        ]
    )
    with tabs[0]:
        safe_run(_tab_overview)(df, result)
    with tabs[1]:
        safe_run(_tab_quality)(result.df, src_key)
    with tabs[2]:
        safe_run(_tab_stats)(df)
    with tabs[3]:
        safe_run(_tab_viz)(df)
    with tabs[4]:
        safe_run(_tab_cross)(df)
    with tabs[5]:
        safe_run(_tab_outliers)(df)
    with tabs[6]:
        safe_run(_tab_model)(df)
