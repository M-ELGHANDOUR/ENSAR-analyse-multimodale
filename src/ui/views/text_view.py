"""Page « Texte & commentaires »."""

from __future__ import annotations

import dataclasses
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from charset_normalizer import from_bytes

from src.config import MAX_TEXT_CHARS, PALETTE, SAMPLES_DIR, SENTIMENT_COLORS
from src.core.exceptions import TextInputError
from src.core.tabular.loader import load_csv
from src.core.text.classification import (
    DEFAULT_RULES,
    UNCLASSIFIED,
    KeywordClassifier,
    SupervisedReport,
    SupervisedTextClassifier,
    TopicResult,
    discover_topics,
    rules_from_frame,
    rules_to_frame,
)
from src.core.text.language import SUPPORTED_LANGUAGES, detect_language
from src.core.text.preprocessing import CleaningConfig, PreprocessingTrace, TextPreprocessor
from src.core.text.sentiment import LEVEL_ORDER, SentimentAnalyzer, Thresholds
from src.core.text.stats import (
    compute_statistics,
    ngram_frequencies,
    split_sentences,
    word_frequencies,
    word_length_distribution,
)
from src.ui.components import download_csv, download_excel, empty_state, page_header, safe_run
from src.ui.theme import SEQUENTIAL_SCALE, show_chart

SAMPLE_TEXT = SAMPLES_DIR / "texte_exemple.txt"
SAMPLE_COMMENTS = SAMPLES_DIR / "commentaires_clients.csv"
LEVELS = [lv.value for lv in LEVEL_ORDER]
LANG_OPTIONS = {"auto": "Détection automatique", "fr": "Français", "en": "Anglais"}
C1 = PALETTE.categorical[0]


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def decode_text(raw: bytes) -> str:
    if len(raw) > MAX_TEXT_CHARS * 4:
        raise TextInputError("Fichier texte trop volumineux.")
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    best = from_bytes(raw).best()
    if best is None:
        raise TextInputError("Encodage du fichier non reconnu.")
    return str(best)


@st.cache_data(show_spinner="Analyse du sentiment…", max_entries=16)
def _sentiments(texts: tuple[str, ...], language: str, thresholds: Thresholds) -> pd.DataFrame:
    return SentimentAnalyzer(thresholds).analyze_many(list(texts), language)


@st.cache_data(show_spinner=False, max_entries=8)
def _wordcloud_png(freqs: tuple[tuple[str, int], ...]) -> bytes | None:
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None
    ramp = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
    top = max(c for _, c in freqs)

    def color(word: str, font_size: int, position: tuple, orientation: int, random_state=None, **kw) -> str:
        weight = dict(freqs).get(word, 1) / top
        return ramp[min(len(ramp) - 1, int(weight * len(ramp)))]

    wc = WordCloud(
        width=1000,
        height=420,
        background_color="white",
        prefer_horizontal=0.95,
        max_words=120,
        relative_scaling=0.5,
        color_func=color,
        random_state=42,
        margin=6,
    )
    wc.generate_from_frequencies(dict(freqs))
    buf = io.BytesIO()
    wc.to_image().save(buf, "PNG")
    return buf.getvalue()


def _parse_dates(s: pd.Series) -> pd.Series:
    """ISO 8601 d'abord (aaaa-mm-jj), puis format français jj/mm/aaaa pour le reste."""
    iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
    fr = pd.to_datetime(s.where(iso.isna()), errors="coerce", format="%d/%m/%Y")
    return iso.fillna(fr)


def _level_bar(counts: pd.Series, title: str) -> go.Figure:
    counts = counts.reindex(LEVELS, fill_value=0)
    total = max(int(counts.sum()), 1)
    fig = go.Figure(
        go.Bar(
            x=counts.index,
            y=counts.values,
            marker_color=[SENTIMENT_COLORS[lv] for lv in counts.index],
            text=[f"{v} ({100 * v / total:.0f} %)" for v in counts.values],
            textposition="outside",
            hovertemplate="%{x} : %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title, xaxis_title=None, yaxis_title="Nombre", showlegend=False, yaxis_range=[0, counts.max() * 1.2 + 1]
    )
    return fig


def _options_panel(prefix: str) -> tuple[CleaningConfig, str]:
    with st.expander("Options de nettoyage et de prétraitement", icon=":material/tune:"):
        c1, c2, c3 = st.columns(3)
        lang = c1.selectbox("Langue", list(LANG_OPTIONS), format_func=LANG_OPTIONS.get, key=f"{prefix}_lang")
        lowercase = c1.checkbox("Minuscules", True, key=f"{prefix}_lower")
        punct = c1.checkbox("Retirer la ponctuation", True, key=f"{prefix}_punct")
        numbers = c2.checkbox("Retirer les nombres", True, key=f"{prefix}_num")
        stop = c2.checkbox("Retirer les mots vides", True, key=f"{prefix}_stop")
        negations = c2.checkbox(
            "Conserver les négations",
            True,
            key=f"{prefix}_neg",
            help="ne, pas, jamais, not… : les retirer inverse le sens d'une phrase.",
        )
        accents = c3.checkbox("Retirer les accents", False, key=f"{prefix}_acc")
        stem = c3.checkbox(
            "Racinisation (Snowball)", False, key=f"{prefix}_stem", help="analyses, analyser, analysé → « analys »."
        )
        min_len = c3.number_input("Longueur min. d'un mot", 1, 10, 2, key=f"{prefix}_minlen")
        extra = st.text_input(
            "Mots vides supplémentaires (séparés par des virgules)",
            key=f"{prefix}_extra",
            placeholder="ex. bonjour, merci, cordialement",
        )
    cfg = CleaningConfig(
        language="fr" if lang == "auto" else lang,
        lowercase=lowercase,
        remove_punctuation=punct,
        remove_numbers=numbers,
        remove_stopwords=stop,
        keep_negations=negations,
        strip_accents=accents,
        stemming=stem,
        min_token_length=int(min_len),
        extra_stopwords=frozenset(w.strip().lower() for w in extra.split(",") if w.strip()),
    )
    return cfg, lang


# --------------------------------------------------------------------------- #
# Onglet 1 : texte unique
# --------------------------------------------------------------------------- #
def _tab_single() -> None:
    source = st.segmented_control(
        "Source", ["Saisir / coller", "Fichier .txt", "Exemple"], default="Saisir / coller", key="single_src"
    )
    if source == "Fichier .txt":
        up = st.file_uploader("Fichier texte", type=["txt", "md"], key="txt_uploader")
        if up is not None:
            st.session_state["single_text"] = decode_text(up.getvalue())
    elif source == "Exemple" and st.session_state.get("single_loaded") != "sample":
        st.session_state["single_text"] = SAMPLE_TEXT.read_text(encoding="utf-8")
        st.session_state["single_loaded"] = "sample"
    text = st.text_area(
        "Texte à analyser",
        key="single_text",
        height=200,
        placeholder="Collez ou saisissez un texte (article, avis, rapport…)",
    )
    if not text or not text.strip():
        empty_state("Saisissez un texte, importez un fichier .txt ou chargez l'exemple.", ":material/edit_note:")
        return
    if len(text) > MAX_TEXT_CHARS:
        raise TextInputError(f"Texte trop long (> {MAX_TEXT_CHARS:,} caractères).")

    cfg, lang_choice = _options_panel("single")
    lang = detect_language(text) if lang_choice == "auto" else lang_choice
    if lang not in SUPPORTED_LANGUAGES:
        st.info(f"Langue détectée : « {lang} ». Statistiques disponibles ; sentiment calculé en français par défaut.")
    cfg = dataclasses.replace(cfg, language=lang if lang in ("fr", "en") else "fr")
    stats = compute_statistics(text, cfg.language)

    m = st.columns(6)
    m[0].metric("Mots", stats.mots)
    m[1].metric("Mots uniques", stats.mots_uniques)
    m[2].metric("Phrases", stats.phrases)
    m[3].metric("Caractères", stats.caracteres, help=f"{stats.caracteres_sans_espaces} sans espaces")
    m[4].metric(
        "Lisibilité",
        f"{stats.lisibilite:.0f}" if stats.lisibilite is not None else "—",
        help="Flesch (EN) / Kandel-Moles (FR) : 0 difficile → 100 très facile.",
    )
    m[5].metric("Lecture", f"{stats.temps_lecture_min:.1f} min", help="Sur la base de 230 mots/minute.")
    st.caption(
        f"Langue : **{SUPPORTED_LANGUAGES.get(lang, lang)}** · niveau de lisibilité : **{stats.niveau_lisibilite}** · "
        f"diversité lexicale (TTR) : **{stats.diversite_lexicale:.2f}** · hapax : **{stats.hapax}** · "
        f"mots/phrase : **{stats.mots_par_phrase}** · longueur moyenne des mots : **{stats.longueur_moy_mot}**"
    )

    pre = TextPreprocessor(cfg)
    trace = PreprocessingTrace()
    tokens = pre.tokens(text, trace)
    words = [t for t in tokens if t[0].isalnum()]

    left, right = st.columns([1, 1], gap="large")
    with left:
        steps = pd.DataFrame(trace.steps, columns=["étape", "jetons"])
        fig = go.Figure(
            go.Bar(
                x=steps["jetons"],
                y=steps["étape"],
                orientation="h",
                marker_color=C1,
                text=steps["jetons"],
                textposition="outside",
                hovertemplate="%{y} : %{x}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Jetons restants après chaque étape",
            xaxis_range=[0, steps["jetons"].max() * 1.2],
            yaxis_autorange="reversed",
            xaxis_title=None,
            yaxis_title=None,
        )
        show_chart(fig, height=260)
    with right:
        st.markdown("##### Texte nettoyé")
        cleaned = " ".join(tokens)
        st.text_area("Texte nettoyé", cleaned, height=170, label_visibility="collapsed", disabled=True)
        st.download_button(
            "Télécharger le texte nettoyé",
            cleaned.encode("utf-8"),
            "texte_nettoye.txt",
            icon=":material/download:",
            on_click="ignore",
        )

    if not words:
        st.warning("Aucun mot après nettoyage : assouplissez les options.")
        return
    top_n = st.slider("Nombre de mots affichés", 5, 40, 15, key="single_topn")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        wf = word_frequencies(words, top_n).iloc[::-1]
        fig = go.Figure(
            go.Bar(
                x=wf["occurrences"],
                y=wf["mot"],
                orientation="h",
                marker_color=C1,
                hovertemplate="%{y} : %{x} (%{customdata:.1f} %)<extra></extra>",
                customdata=wf["part_%"],
            )
        )
        fig.update_layout(title="Mots les plus fréquents", xaxis_title="Occurrences", yaxis_title=None)
        show_chart(fig, height=max(300, 22 * len(wf) + 100))
    with c2:
        ng = ngram_frequencies(words, 2, top_n).iloc[::-1]
        if ng.empty or ng["occurrences"].max() < 2:
            st.markdown("##### Bigrammes")
            st.caption("Aucune paire de mots répétée.")
        else:
            fig = go.Figure(
                go.Bar(
                    x=ng["occurrences"],
                    y=ng["n-gramme"],
                    orientation="h",
                    marker_color=C1,
                    hovertemplate="%{y} : %{x}<extra></extra>",
                )
            )
            fig.update_layout(title="Bigrammes les plus fréquents", xaxis_title="Occurrences", yaxis_title=None)
            show_chart(fig, height=max(300, 22 * len(ng) + 100))

    freqs = tuple(word_frequencies(words, 150).set_index("mot")["occurrences"].items())
    png = _wordcloud_png(freqs)
    if png:
        st.markdown("##### Nuage de mots")
        st.image(png, width="stretch")
        st.caption("Taille et teinte proportionnelles à la fréquence (après nettoyage).")

    with st.expander("Distribution de la longueur des mots", icon=":material/bar_chart:"):
        wl = word_length_distribution(words)
        fig = go.Figure(
            go.Bar(x=wl["longueur"], y=wl["mots"], marker_color=C1, hovertemplate="%{x} lettres : %{y}<extra></extra>")
        )
        fig.update_layout(title="Longueur des mots (lettres)", xaxis_title="Lettres", yaxis_title="Mots", bargap=0.15)
        show_chart(fig, height=300)

    st.markdown("##### :material/sentiment_satisfied: Sentiment")
    st.caption("Calculé sur le texte brut (et non nettoyé) : ponctuation, majuscules et négations portent du sens.")
    sentences = split_sentences(text)
    res = _sentiments(tuple(sentences), lang if lang in ("fr", "en") else "fr", Thresholds())
    overall = SentimentAnalyzer().analyze(text, lang if lang in ("fr", "en") else "fr")
    c1, c2 = st.columns([1, 3], gap="large")
    with c1:
        st.metric("Sentiment global", overall.level.value, f"score {overall.score:+.2f}", delta_color="off")
        st.caption(overall.reason)
        st.dataframe(res["sentiment"].value_counts().reindex(LEVELS, fill_value=0).rename("phrases"))
    with c2:
        fig = go.Figure()
        for level in LEVELS:
            part = res[res["sentiment"] == level]
            if part.empty:
                continue
            fig.add_trace(
                go.Bar(
                    x=part.index + 1,
                    y=part["score"],
                    width=0.8,
                    name=level,
                    marker_color=SENTIMENT_COLORS[level],
                    customdata=part["texte"].str.slice(0, 90),
                    hovertemplate="Phrase %{x} : %{y:+.2f}<br>%{customdata}<extra></extra>",
                )
            )
        fig.add_hline(y=0, line_color=PALETTE.axis, line_width=1)
        fig.update_layout(
            title="Score de sentiment par phrase",
            xaxis_title="Phrase n°",
            yaxis_title="Score [-1 ; 1]",
            yaxis_range=[-1.05, 1.05],
            barmode="overlay",
            bargap=0.2,
        )
        show_chart(fig, height=340)
    with st.expander("Détail par phrase"):
        st.dataframe(res[["texte", "score", "sentiment", "raison"]], hide_index=True)


# --------------------------------------------------------------------------- #
# Jeu de commentaires partagé (onglets 2 et 3)
# --------------------------------------------------------------------------- #
def _guess_text_column(df: pd.DataFrame) -> str:
    text_cols = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    if not text_cols:
        return df.columns[0]
    return max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())


def _batch_source(prefix: str) -> dict | None:
    batch = st.session_state.get("batch")
    if batch is not None:
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.caption(f":material/dataset: Jeu chargé : **{batch['name']}** — {len(batch['df'])} ligne(s)")
        if c2.button("Changer", key=f"{prefix}_change", icon=":material/swap_horiz:", width="stretch"):
            for k in ("batch", "cls_supervised", "cls_topics"):
                st.session_state.pop(k, None)
            st.rerun()
        return batch
    with st.container(border=True):
        mode = st.segmented_control(
            "Source des commentaires",
            ["Fichier CSV", "Fichier .txt", "Coller", "Exemple"],
            default="Exemple",
            key=f"{prefix}_mode",
        )
        df, name = None, None
        if mode == "Fichier CSV":
            up = st.file_uploader(
                "CSV contenant une colonne de commentaires", type=["csv", "tsv", "txt"], key=f"{prefix}_csv"
            )
            if up is not None:
                df, name = load_csv(up.getvalue(), infer=False).df, up.name
        elif mode == "Fichier .txt":
            up = st.file_uploader("Un commentaire par ligne", type=["txt"], key=f"{prefix}_txt")
            if up is not None:
                lines = [ln.strip() for ln in decode_text(up.getvalue()).splitlines() if ln.strip()]
                df, name = pd.DataFrame({"commentaire": lines}), up.name
        elif mode == "Coller":
            pasted = st.text_area("Un commentaire par ligne", key=f"{prefix}_paste", height=160)
            if st.button("Valider", key=f"{prefix}_paste_ok") and pasted.strip():
                df = pd.DataFrame({"commentaire": [ln.strip() for ln in pasted.splitlines() if ln.strip()]})
                name = "texte collé"
        elif mode == "Exemple":
            if st.button(
                "Charger les 72 commentaires clients d'exemple",
                key=f"{prefix}_sample",
                icon=":material/dataset:",
                type="primary",
            ):
                df, name = pd.read_csv(SAMPLE_COMMENTS), SAMPLE_COMMENTS.name
        if df is not None and not df.empty:
            st.session_state["batch"] = {"df": df.reset_index(drop=True), "name": name}
            st.rerun()
    return None


def _batch_columns(df: pd.DataFrame, prefix: str) -> tuple[str, str | None, str | None]:
    cols = list(df.columns)
    c1, c2, c3 = st.columns(3)
    text_col = c1.selectbox("Colonne de texte", cols, index=cols.index(_guess_text_column(df)), key=f"{prefix}_textcol")
    others = ["(aucune)", *[c for c in cols if c != text_col]]
    date_guess = next((c for c in others if "date" in c.lower()), "(aucune)")
    date_col = c2.selectbox("Colonne de date (optionnel)", others, index=others.index(date_guess), key=f"{prefix}_datecol")
    cat_guess = next(
        (c for c in others if c.lower() in {"categorie", "catégorie", "category", "label", "classe", "motif"}), "(aucune)"
    )
    cat_col = c3.selectbox("Colonne de catégorie (optionnel)", others, index=others.index(cat_guess), key=f"{prefix}_catcol")
    return text_col, None if date_col == "(aucune)" else date_col, None if cat_col == "(aucune)" else cat_col


def _thresholds_panel() -> tuple[Thresholds, str]:
    with st.expander("Langue et seuils des 5 niveaux", icon=":material/tune:"):
        c1, c2 = st.columns([1, 3])
        lang = c1.selectbox(
            "Langue",
            list(LANG_OPTIONS),
            format_func=LANG_OPTIONS.get,
            key="batch_lang",
            help="Auto : détection par commentaire (repli sur le français pour les textes courts).",
        )
        with c2:
            crit, neg = st.slider("Critique ≤ … < Négatif ≤ …", -1.0, 0.0, (-0.6, -0.05), 0.05, key="thr_neg")
            pos, vpos = st.slider("Positif ≥ … < Très positif ≥ …", 0.0, 1.0, (0.05, 0.5), 0.05, key="thr_pos")
        st.caption(
            "« Critique » regroupe aussi les messages négatifs ou neutres contenant un terme d'escalade "
            "(arnaque, plainte, avocat, inadmissible, plus jamais…) : ce sont les messages à traiter en priorité."
        )
    try:
        return Thresholds(very_positive=vpos, positive=pos, negative=neg, critical=crit), lang
    except ValueError as exc:
        st.warning(str(exc))
        return Thresholds(), lang


# --------------------------------------------------------------------------- #
# Onglet 2 : lot de commentaires
# --------------------------------------------------------------------------- #
def _tab_batch() -> None:
    batch = _batch_source("batch")
    if batch is None:
        return
    df = batch["df"]
    text_col, date_col, cat_col = _batch_columns(df, "batch")
    thresholds, lang = _thresholds_panel()
    texts = tuple(df[text_col].fillna("").astype(str))
    res = _sentiments(texts, lang, thresholds)
    full = pd.concat([df.reset_index(drop=True), res.drop(columns="texte")], axis=1)
    st.session_state["batch_sentiment"] = full

    counts = full["sentiment"].value_counts()
    n = len(full)
    m = st.columns(5)
    m[0].metric("Commentaires", n)
    m[1].metric("Positifs", f"{(counts.get('Très positif', 0) + counts.get('Positif', 0)) / n:.0%}")
    m[2].metric("Neutres", f"{counts.get('Neutre', 0) / n:.0%}")
    m[3].metric("Négatifs + critiques", f"{(counts.get('Négatif', 0) + counts.get('Critique', 0)) / n:.0%}")
    m[4].metric("Critiques", int(counts.get("Critique", 0)), help="À traiter en priorité.")

    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        show_chart(_level_bar(full["sentiment"].value_counts(), "Répartition des sentiments"), height=360)
    with c2:
        if cat_col:
            ct = pd.crosstab(full[cat_col].astype(str), full["sentiment"], normalize="index").reindex(
                columns=LEVELS, fill_value=0
            )
            fig = go.Figure()
            for level in LEVELS:
                fig.add_trace(
                    go.Bar(
                        y=ct.index,
                        x=ct[level],
                        name=level,
                        orientation="h",
                        marker=dict(color=SENTIMENT_COLORS[level], line=dict(color=PALETTE.surface, width=2)),
                        hovertemplate=f"%{{y}} — {level} : %{{x:.0%}}<extra></extra>",
                    )
                )
            fig.update_layout(
                barmode="stack",
                title=f"Sentiment par {cat_col}",
                legend=dict(traceorder="normal", y=-0.12, yanchor="top", orientation="h"),
                margin=dict(t=48, b=70),
                xaxis_tickformat=".0%",
                xaxis_title=None,
                yaxis_title=None,
                barcornerradius=0,
            )
            show_chart(fig, height=360)
        elif date_col:
            d = full.assign(_d=_parse_dates(full[date_col])).dropna(subset=["_d"])
            weekly = d.set_index("_d")["score"].resample("W-MON").agg(["mean", "count"]).dropna()
            fig = go.Figure(
                go.Scatter(
                    x=weekly.index,
                    y=weekly["mean"],
                    mode="lines+markers",
                    line=dict(color=C1),
                    customdata=weekly["count"],
                    name="score moyen",
                    hovertemplate="Semaine du %{x|%d/%m/%Y}<br>score %{y:+.2f} (%{customdata} comm.)<extra></extra>",
                )
            )
            fig.add_hline(y=0, line_color=PALETTE.axis, line_width=1)
            fig.update_layout(
                title="Score moyen par semaine",
                xaxis_tickformat="%d/%m/%y",
                yaxis_range=[-1, 1],
                xaxis_title=None,
                yaxis_title="Score",
            )
            show_chart(fig, height=360)
        else:
            fig = go.Figure(go.Histogram(x=full["score"], xbins=dict(start=-1, end=1, size=0.1)))
            fig.update_layout(title="Distribution des scores", xaxis_title="Score", yaxis_title="Commentaires", bargap=0.05)
            show_chart(fig, height=360)

    if date_col and cat_col:
        d = full.assign(_d=_parse_dates(full[date_col])).dropna(subset=["_d"])
        weekly = d.set_index("_d")["score"].resample("W-MON").mean().dropna()
        fig = go.Figure(
            go.Scatter(x=weekly.index, y=weekly.values, mode="lines+markers", line=dict(color=C1), name="score moyen")
        )
        fig.add_hline(y=0, line_color=PALETTE.axis, line_width=1)
        fig.update_layout(
            title="Score moyen par semaine",
            xaxis_tickformat="%d/%m/%y",
            yaxis_range=[-1, 1],
            xaxis_title=None,
            yaxis_title="Score",
        )
        show_chart(fig, height=280)

    critical = full[full["sentiment"] == "Critique"]
    if not critical.empty:
        with st.expander(
            f"{len(critical)} commentaire(s) critique(s) à traiter en priorité",
            icon=":material/priority_high:",
            expanded=True,
        ):
            st.dataframe(
                critical[[text_col, "score", "raison"] + ([cat_col] if cat_col else [])],
                hide_index=True,
                column_config={"score": st.column_config.NumberColumn(format="%+.2f")},
            )

    st.markdown("##### Tous les commentaires")
    c1, c2 = st.columns([2, 1])
    keep = c1.pills("Niveaux affichés", LEVELS, selection_mode="multi", default=LEVELS, key="batch_levels")
    query = c2.text_input("Rechercher", key="batch_query", placeholder="mot-clé…")
    view = full[full["sentiment"].isin(keep or LEVELS)]
    if query:
        view = view[view[text_col].astype(str).str.contains(query, case=False, regex=False)]
    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "score": st.column_config.NumberColumn(format="%+.2f"),
            text_col: st.column_config.TextColumn(width="large"),
        },
    )
    c1, c2, _ = st.columns([1, 1, 3])
    with c1:
        download_csv(full, "sentiments_commentaires.csv", key="dl_sent_csv")
    with c2:
        download_excel(full, "sentiments_commentaires.xlsx", key="dl_sent_xlsx")
    st.caption(
        "Méthode : VADER-FR (lexique) amélioré — découpage en propositions, expressions idiomatiques, "
        "lexique métier, faux-amis neutralisés. Ironie et sarcasme restent mal détectés."
    )


# --------------------------------------------------------------------------- #
# Onglet 3 : classification
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Validation croisée du modèle…", max_entries=8)
def _supervised(texts: tuple[str, ...], labels: tuple[str, ...]) -> tuple[SupervisedReport, SupervisedTextClassifier]:
    clf = SupervisedTextClassifier()
    report = clf.evaluate(list(texts), list(labels))
    return report, clf


@st.cache_data(show_spinner="Recherche de thèmes…", max_entries=8)
def _topics(texts: tuple[str, ...], k: int) -> TopicResult:
    return discover_topics(list(texts), k)


def _category_colors(categories: list[str]) -> dict[str, str]:
    """Couleur fixée par l'ordre des règles (jamais par le rang) ; « Non classé » en gris."""
    colors = {c: PALETTE.categorical[i % len(PALETTE.categorical)] for i, c in enumerate(categories) if c != UNCLASSIFIED}
    colors[UNCLASSIFIED] = "#9c9c9c"
    return colors


def _confusion_fig(cm: pd.DataFrame, title: str) -> go.Figure:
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
    fig.update_layout(title=title, xaxis_title="Prédit", yaxis_title="Réel", yaxis_autorange="reversed")
    return fig


def _rules_mode(df: pd.DataFrame, text_col: str, cat_col: str | None) -> None:
    if "rules_df" not in st.session_state:
        st.session_state["rules_df"] = rules_to_frame(DEFAULT_RULES)
    with st.expander("Règles de classification (modifiables)", icon=":material/rule:", expanded=False):
        st.caption(
            "Une ligne par catégorie ; mots-clés séparés par des virgules ; `*` = suffixe libre "
            "(« rembours* » couvre remboursement, rembourser…). Accents et majuscules ignorés."
        )
        edited = st.data_editor(
            st.session_state["rules_df"],
            num_rows="dynamic",
            key="rules_editor",
            hide_index=True,
            column_config={
                "mots_clés": st.column_config.TextColumn(width="large"),
                "poids": st.column_config.NumberColumn(min_value=0.1, max_value=5.0, step=0.1),
            },
        )
        if st.button("Revenir aux règles par défaut", icon=":material/restart_alt:"):
            st.session_state["rules_df"] = rules_to_frame(DEFAULT_RULES)
            st.session_state.pop("rules_editor", None)
            st.rerun()
    rules = rules_from_frame(edited)
    if not rules:
        st.warning("Aucune règle valide.")
        return
    pred = KeywordClassifier(rules).predict(df[text_col].tolist())
    result = pd.concat([df.reset_index(drop=True), pred.drop(columns="texte")], axis=1)
    order = [r.name for r in rules] + [UNCLASSIFIED]
    colors = _category_colors(order)

    counts = result["catégorie"].value_counts().reindex(order, fill_value=0)
    counts = counts[counts > 0].sort_values()
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        fig = go.Figure(
            go.Bar(
                x=counts.values,
                y=counts.index,
                orientation="h",
                marker_color=[colors[c] for c in counts.index],
                text=[f"{v} ({100 * v / len(result):.0f} %)" for v in counts.values],
                textposition="outside",
                hovertemplate="%{y} : %{x}<extra></extra>",
            )
        )
        fig.update_layout(
            title="Répartition par catégorie (règles)",
            xaxis_title="Commentaires",
            yaxis_title=None,
            xaxis_range=[0, counts.max() * 1.25],
        )
        show_chart(fig, height=max(300, 34 * len(counts) + 110))
    with c2:
        sentiment = _sentiments(tuple(result[text_col].fillna("").astype(str)), "auto", Thresholds())
        result["sentiment"] = sentiment["sentiment"].to_numpy()
        ct = pd.crosstab(result["catégorie"], result["sentiment"]).reindex(
            index=[c for c in order if c in counts.index], columns=LEVELS, fill_value=0
        )
        fig = go.Figure(
            go.Heatmap(
                z=ct.values,
                x=ct.columns,
                y=ct.index,
                colorscale=SEQUENTIAL_SCALE,
                xgap=2,
                ygap=2,
                text=ct.values,
                texttemplate="%{text}",
                hovertemplate="%{y} × %{x} : %{z}<extra></extra>",
            )
        )
        fig.update_layout(title="Catégorie × sentiment", yaxis_autorange="reversed")
        show_chart(fig, height=max(300, 34 * len(counts) + 110))

    if cat_col:
        truth = df[cat_col].astype(str).reset_index(drop=True)
        acc = (truth == result["catégorie"]).mean()
        st.info(
            f"Accord avec la colonne « {cat_col} » : **{acc:.0%}**. Attention : score optimiste si les règles ont été "
            "écrites en regardant ces mêmes données.",
            icon=":material/fact_check:",
        )
        labels = sorted(set(truth) | set(result["catégorie"]))
        cm = pd.crosstab(truth, result["catégorie"]).reindex(index=labels, columns=labels, fill_value=0)
        show_chart(_confusion_fig(cm, "Règles vs étiquettes"), height=420)

    st.markdown("##### Résultats détaillés")
    cats = st.pills("Catégories", order, selection_mode="multi", default=order, key="rules_filter")
    st.dataframe(
        result[result["catégorie"].isin(cats or order)],
        hide_index=True,
        column_config={
            "confiance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            text_col: st.column_config.TextColumn(width="large"),
        },
    )
    download_csv(result, "classification_regles.csv", key="dl_rules")


def _supervised_mode(df: pd.DataFrame, text_col: str, cat_col: str | None) -> None:
    candidates = [c for c in df.columns if c != text_col and 2 <= df[c].nunique() <= 50]
    if not candidates:
        st.info(
            "Il faut une colonne d'étiquettes (2 à 50 catégories) pour entraîner un modèle. "
            "Astuce : exportez les résultats des règles, corrigez-les, puis réimportez-les.",
            icon=":material/info:",
        )
        return
    label_col = st.selectbox(
        "Colonne d'étiquettes (vérité terrain)",
        candidates,
        index=candidates.index(cat_col) if cat_col in candidates else 0,
        key="sup_label",
    )
    labeled = df[df[label_col].notna() & df[text_col].notna()]
    unlabeled = df[df[label_col].isna() & df[text_col].notna()]
    st.caption(
        f"{len(labeled)} exemple(s) étiqueté(s), {labeled[label_col].nunique()} catégories. "
        "TF-IDF (mots 1-2 + caractères 3-5) → régression logistique équilibrée ; validation croisée stratifiée."
    )
    report, clf = _supervised(tuple(labeled[text_col].astype(str)), tuple(labeled[label_col].astype(str)))
    m = st.columns(4)
    m[0].metric("Exactitude (CV)", f"{report.accuracy:.0%}", f"{report.accuracy - report.baseline_accuracy:+.0%} vs naïf")
    m[1].metric("F1 macro (CV)", f"{report.f1_macro:.2f}", f"{report.f1_macro - report.baseline_f1_macro:+.2f} vs naïf")
    m[2].metric("Référence naïve", f"{report.baseline_accuracy:.0%}", help="Prédit toujours la classe la plus fréquente.")
    m[3].metric("Plis de validation", report.n_splits)
    if len(labeled) < 200:
        st.caption(
            ":material/info: Avec moins de ~200 exemples, les scores sont instables : "
            "étiquetez davantage de données pour un modèle fiable."
        )
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        show_chart(_confusion_fig(report.confusion, "Matrice de confusion (validation croisée)"), height=420)
    with c2:
        st.markdown("##### Termes les plus discriminants")
        st.dataframe(pd.DataFrame({k: v[:8] for k, v in report.top_terms.items()}), hide_index=True)
        st.markdown("##### Rapport par classe")
        st.dataframe(
            report.report.style.format(
                {"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}
            )
        )
    with st.expander("Erreurs de la validation croisée"):
        errors = report.cv_predictions[report.cv_predictions["réel"] != report.cv_predictions["prédit (CV)"]]
        st.dataframe(errors, hide_index=True)

    st.markdown("##### Prédire de nouveaux textes")
    new = st.text_area(
        "Un texte par ligne",
        key="sup_new",
        height=110,
        placeholder="Ex. : Je n'arrive pas à payer avec ma carte\nComment exporter mon tableau ?",
    )
    texts = [ln for ln in new.splitlines() if ln.strip()]
    if texts:
        st.dataframe(
            clf.predict(texts),
            hide_index=True,
            column_config={"probabilité": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
        )
    if not unlabeled.empty:
        st.markdown(f"##### Lignes non étiquetées du fichier ({len(unlabeled)})")
        preds = clf.predict(unlabeled[text_col].astype(str).tolist())
        st.dataframe(preds, hide_index=True)
        download_csv(preds, "predictions_non_etiquetees.csv", key="dl_sup_pred")


def _topics_mode(df: pd.DataFrame, text_col: str) -> None:
    k = st.slider("Nombre de thèmes", 2, 12, 5, key="topics_k")
    res = _topics(tuple(df[text_col].dropna().astype(str)), k)
    colors = {f"Thème {i + 1}": PALETTE.categorical[i] if i < 8 else "#9c9c9c" for i in range(k)}
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.dataframe(
            res.topics, hide_index=True, column_config={"mots_principaux": st.column_config.TextColumn(width="large")}
        )
        st.caption(
            "Thèmes trouvés par factorisation de matrice non négative (NMF) sur TF-IDF. "
            "Nommez-les vous-même à partir de leurs mots principaux."
        )
    with c2:
        t = res.topics.sort_values("documents")
        fig = go.Figure(
            go.Bar(
                x=t["documents"],
                y=t["thème"],
                orientation="h",
                marker_color=[colors[x] for x in t["thème"]],
                customdata=t["mots_principaux"],
                hovertemplate="%{y} : %{x} textes<br>%{customdata}<extra></extra>",
            )
        )
        fig.update_layout(title="Textes par thème", xaxis_title="Textes", yaxis_title=None)
        show_chart(fig, height=max(280, 34 * k + 110))
    st.dataframe(res.assignments, hide_index=True, column_config={"texte": st.column_config.TextColumn(width="large")})
    download_csv(res.assignments, "themes.csv", key="dl_topics")


def _tab_classification() -> None:
    batch = _batch_source("cls")
    if batch is None:
        return
    df = batch["df"]
    text_col, _, cat_col = _batch_columns(df, "cls")
    method = st.segmented_control(
        "Méthode",
        ["Règles (mots-clés)", "Apprentissage supervisé", "Découverte de thèmes"],
        default="Règles (mots-clés)",
        key="cls_method",
    )
    if method == "Règles (mots-clés)":
        _rules_mode(df, text_col, cat_col)
    elif method == "Apprentissage supervisé":
        _supervised_mode(df, text_col, cat_col)
    elif method == "Découverte de thèmes":
        _topics_mode(df, text_col)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render() -> None:
    page_header(
        "Analyse de texte & commentaires",
        "Nettoyage, statistiques, sentiment à 5 niveaux et classification des messages.",
        ":material/article:",
    )
    tabs = st.tabs(["Texte unique", "Lot de commentaires (sentiment)", "Classification"])
    with tabs[0]:
        safe_run(_tab_single)()
    with tabs[1]:
        safe_run(_tab_batch)()
    with tabs[2]:
        safe_run(_tab_classification)()
