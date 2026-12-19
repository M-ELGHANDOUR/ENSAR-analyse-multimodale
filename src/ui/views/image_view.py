"""Page « Images »."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import PALETTE, PREVIEW_MAX_SIDE, SAMPLES_DIR
from src.core.exceptions import AnalysisError
from src.core.image import forensics as fx
from src.core.image.io import LoadedImage, encode, load_image, thumbnail, to_rgb
from src.core.image.metadata import basic_pixel_stats, channel_histograms, compute_metadata, dominant_colors
from src.core.image.quality import (
    auto_enhance,
    available_sr_models,
    denoise,
    draw_box,
    gray_world_white_balance,
    make_psf,
    richardson_lucy,
    sharpness_report,
    side_by_side_compare,
    unsharp_mask,
    upscale,
    zoom,
)
from src.core.image.transforms import RESAMPLING, Step, apply_pipeline
from src.ui.components import empty_state, page_header, safe_run
from src.ui.theme import show_chart

SAMPLES = ("cafe.jpg", "chat.jpg", "chat_flou.jpg", "cafe_retouche.jpg")
CHANNEL_COLORS = {
    "Rouge": PALETTE.rgb[0],
    "Vert": PALETTE.rgb[1],
    "Bleu": PALETTE.rgb[2],
    "Luminance": PALETTE.ink_secondary,
}
PROCESS_MAX_SIDE = 2000


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
@st.cache_resource(max_entries=24, show_spinner=False)
def _loaded(raw: bytes, name: str) -> LoadedImage:
    return load_image(raw, name)


@st.cache_data(max_entries=48, show_spinner=False)
def _diagnostic(raw: bytes, name: str) -> dict[str, object]:
    li = _loaded(raw, name)
    rep = sharpness_report(li.image)
    w, h = li.image.size
    return {
        "image": name,
        "format": li.format,
        "dimensions": f"{w}×{h}",
        "Mpx": round(w * h / 1e6, 2),
        "netteté (LoG)": round(rep.sharpness, 1),
        "bruit σ": round(rep.noise_sigma, 2),
        "diagnostic": rep.verdict,
        "EXIF": "oui" if li.original.getexif() else "non",
    }


@st.cache_data(max_entries=12, show_spinner="Analyse d'authenticité (ELA, bruit, spectre, clones)…")
def _forensics(raw: bytes, name: str) -> dict[str, object]:
    li = _loaded(raw, name)
    meta = compute_metadata(li)
    ela = fx.error_level_analysis(li.image)
    noise = fx.noise_map(li.image)
    spectrum = fx.fourier_spectrum(li.image)
    clones = fx.copy_move_detection(li.image)
    signals = fx.metadata_signals(li, meta) + fx.signal_from_analyses(ela, noise, spectrum, clones, li.format == "JPEG")
    return {
        "signals": signals,
        "verdict": fx.verdict(signals),
        "ela": ela,
        "noise": noise,
        "spectrum": spectrum,
        "clones": clones,
    }


@st.cache_data(max_entries=12, show_spinner="Traitement de l'image…")
def _enhance(raw: bytes, name: str, params: tuple, full_res: bool) -> tuple[Image.Image, list[str]]:
    img = to_rgb(_loaded(raw, name).image)
    steps: list[str] = []
    if not full_res and max(img.size) > PROCESS_MAX_SIDE:
        img = thumbnail(img, PROCESS_MAX_SIDE)
        steps.append(f"Travail sur une copie réduite à {PROCESS_MAX_SIDE} px (aperçu rapide)")
    p = dict(params)
    if p["mode"] == "auto":
        res = auto_enhance(img)
        return res.image, steps + res.steps
    if p["wb"]:
        img = gray_world_white_balance(img)
        steps.append("Balance des blancs (monde gris)")
    if p["denoise"] > 0:
        img = denoise(img, float(p["denoise"]))
        steps.append(f"Débruitage NL-means (h = {p['denoise']})")
    if p["deblur"] != "aucune":
        img = richardson_lucy(img, make_psf(p["deblur"], p["psf_size"], p["psf_angle"]), p["iterations"])
        steps.append(f"Déconvolution Richardson-Lucy ({p['deblur']}, taille {p['psf_size']}, {p['iterations']} itérations)")
    if p["sharpen"] > 0:
        img = unsharp_mask(img, radius=p["sharpen_radius"], amount=p["sharpen"])
        steps.append(f"Accentuation (rayon {p['sharpen_radius']}, intensité {p['sharpen']})")
    if p["clahe"] > 0:
        from src.core.image.transforms import clahe

        img = clahe(img, clip_limit=p["clahe"])
        steps.append(f"Égalisation CLAHE (limite {p['clahe']})")
    if p["scale"] > 1:
        img = upscale(img, p["scale"], p["scale_method"])
        steps.append(f"Agrandissement ×{p['scale']} ({p['scale_method']})")
    return img, steps or ["Aucun traitement sélectionné"]


def _preview(img: Image.Image) -> Image.Image:
    return thumbnail(img, PREVIEW_MAX_SIDE)


# --------------------------------------------------------------------------- #
# Sélection des images
# --------------------------------------------------------------------------- #
def _source_panel() -> dict[str, bytes]:
    store: dict[str, bytes] = st.session_state.setdefault("images", {})
    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        files = c1.file_uploader(
            "Importer des images (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key="img_uploader",
        )
        for f in files or []:
            store.setdefault(f.name, f.getvalue())
        if c2.button("Charger les exemples", icon=":material/photo_library:", width="stretch"):
            for name in SAMPLES:
                store[name] = (SAMPLES_DIR / name).read_bytes()
        if c2.button("Vider", icon=":material/delete:", width="stretch", disabled=not store):
            store.clear()
            st.rerun()
    return store


def _batch_overview(store: dict[str, bytes]) -> None:
    rows = []
    for name, raw in store.items():
        try:
            rows.append(_diagnostic(raw, name))
        except AnalysisError as exc:
            rows.append({"image": name, "diagnostic": f"Erreur : {exc}"})
    table = pd.DataFrame(rows)
    blurry = table[table["diagnostic"].astype(str).str.contains("flou", case=False)]
    label = f"Diagnostic du lot : {len(table)} image(s)" + (f" — {len(blurry)} floue(s)" if len(blurry) else "")
    with st.expander(label, icon=":material/grid_view:", expanded=len(store) > 1):
        top = max(float(table.get("netteté (LoG)", pd.Series([1])).max() or 1), 1)
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "netteté (LoG)": st.column_config.ProgressColumn(min_value=0, max_value=top, format="%.1f"),
            },
        )
        st.caption(
            "Netteté = variance du Laplacien de Gaussienne (robuste au bruit) : < 10 flou marqué, < 18 léger flou. "
            "Bruit = méthode d'Immerkær sur les zones plates."
        )


# --------------------------------------------------------------------------- #
# Onglets
# --------------------------------------------------------------------------- #
def _tab_overview(li: LoadedImage) -> None:
    meta = compute_metadata(li)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.image(_preview(li.image), width="stretch", caption=li.name)
        stats = basic_pixel_stats(li.image)
        m = st.columns(len(stats))
        for col, (k, v) in zip(m, stats.items(), strict=True):
            col.metric(k, v)
    with c2:
        st.markdown("##### Métadonnées")
        st.dataframe(
            pd.DataFrame({"propriété": list(meta.basic), "valeur": [str(v) for v in meta.basic.values()]}),
            hide_index=True,
            height=520,
        )

    if meta.gps:
        st.warning(
            "Cette image contient sa position GPS. Pensez à la retirer avant de la partager "
            "(les exports de l'application sont automatiquement nettoyés).",
            icon=":material/location_on:",
        )
        st.map(pd.DataFrame([{"lat": meta.gps["latitude"], "lon": meta.gps["longitude"]}]), zoom=11, height=280)
    if meta.exif:
        with st.expander(f"EXIF ({len(meta.exif)} champs)", icon=":material/photo_camera:"):
            st.dataframe(pd.DataFrame({"champ": list(meta.exif), "valeur": list(meta.exif.values())}), hide_index=True)
    else:
        st.caption(":material/info: Aucune donnée EXIF (appareil, réglages, date) dans ce fichier.")
    if meta.text_chunks:
        with st.expander("Blocs texte PNG", icon=":material/notes:"):
            st.json(meta.text_chunks)
    if meta.xmp:
        with st.expander("XMP brut", icon=":material/code:"):
            st.code(meta.xmp[:6000], language="xml")

    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        hist = channel_histograms(li.image)
        fig = go.Figure()
        for name, color in CHANNEL_COLORS.items():
            part = hist[hist["canal"] == name]
            fig.add_trace(
                go.Scatter(
                    x=part["intensité"],
                    y=part["pixels"],
                    mode="lines",
                    name=name,
                    line=dict(
                        color=color, width=2 if name != "Luminance" else 1.5, dash="solid" if name != "Luminance" else "dot"
                    ),
                    hovertemplate=f"{name} %{{x}} : %{{y}} px<extra></extra>",
                )
            )
        fig.update_layout(
            title="Histogramme des intensités",
            xaxis_title="Intensité (0-255)",
            yaxis_title="Pixels",
            hovermode="x unified",
            xaxis_range=[0, 255],
        )
        show_chart(fig, height=340)
    with c2:
        st.markdown("##### Couleurs dominantes")
        dom = dominant_colors(li.image)
        html = "".join(
            f'<div style="display:flex;align-items:center;gap:.6rem;margin:.25rem 0">'
            f'<span class="ensar-swatch" style="background:{color};width:56px;height:28px"></span>'
            f'<code>{color}</code><span class="ensar-muted">{share:.1f} %</span></div>'
            for color, share in dom.itertuples(index=False, name=None)
        )
        st.html(html)


def _tab_transform(li: LoadedImage) -> None:
    img = li.image
    w, h = img.size
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown("**Géométrie**")
        angle = st.slider("Rotation (°)", -180, 180, 0, 1, key="tf_angle")
        expand = st.checkbox("Agrandir le cadre pour ne rien couper", True, key="tf_expand")
        fh = st.checkbox("Miroir horizontal", key="tf_fh")
        fv = st.checkbox("Miroir vertical", key="tf_fv")
        xr = st.slider("Recadrage horizontal (%)", 0, 100, (0, 100), key="tf_crop_x")
        yr = st.slider("Recadrage vertical (%)", 0, 100, (0, 100), key="tf_crop_y")
    with c2:
        st.markdown("**Taille & couleur**")
        do_resize = st.toggle("Redimensionner", key="tf_resize")
        new_w = st.number_input("Largeur (px)", 8, 8000, min(w, 800), key="tf_w", disabled=not do_resize)
        method = st.selectbox("Interpolation", list(RESAMPLING), index=3, key="tf_method", disabled=not do_resize)
        gray = st.checkbox("Niveaux de gris", key="tf_gray")
        tone = st.radio("Effet", ["Aucun", "Négatif", "Sépia"], horizontal=True, key="tf_tone")
        brightness = st.slider("Luminosité", 0.0, 3.0, 1.0, 0.05, key="tf_b")
        contrast = st.slider("Contraste", 0.0, 3.0, 1.0, 0.05, key="tf_c")
        saturation = st.slider("Saturation", 0.0, 3.0, 1.0, 0.05, key="tf_s", disabled=gray)
    with c3:
        st.markdown("**Filtres**")
        flt = st.radio(
            "Filtre",
            ["Aucun", "Flou gaussien", "Accentuation", "Égalisation CLAHE", "Contours (Canny)", "Seuillage (Otsu)"],
            key="tf_filter",
        )
        radius = st.slider("Rayon du flou", 0.5, 15.0, 2.0, 0.5, key="tf_radius", disabled=flt != "Flou gaussien")
        low, high = st.slider("Seuils Canny", 0, 255, (80, 160), key="tf_canny", disabled=flt != "Contours (Canny)")

    steps: list[Step] = []
    if xr != (0, 100) or yr != (0, 100):
        steps.append(Step("recadrer", {"left": xr[0], "top": yr[0], "right": xr[1], "bottom": yr[1]}))
    if angle:
        steps.append(Step("pivoter", {"angle": angle, "expand": expand}))
    if fh or fv:
        steps.append(Step("miroir", {"horizontal": fh, "vertical": fv}))
    if do_resize:
        steps.append(Step("redimensionner", {"width": int(new_w), "keep_ratio": True, "method": method}))
    if gray:
        steps.append(Step("niveaux_de_gris"))
    if (brightness, contrast, saturation) != (1.0, 1.0, 1.0):
        steps.append(Step("ajustements", {"brightness": brightness, "contrast": contrast, "saturation": saturation}))
    if tone == "Négatif":
        steps.append(Step("negatif"))
    elif tone == "Sépia":
        steps.append(Step("sepia"))
    filter_steps = {
        "Flou gaussien": Step("flou_gaussien", {"radius": radius}),
        "Accentuation": Step("accentuation"),
        "Égalisation CLAHE": Step("egalisation_clahe"),
        "Contours (Canny)": Step("contours_canny", {"low": low, "high": high}),
        "Seuillage (Otsu)": Step("seuillage_otsu"),
    }
    if flt in filter_steps:
        steps.append(filter_steps[flt])

    out = apply_pipeline(img, steps)
    st.code(" → ".join(s.describe() for s in steps) or "(aucune transformation)", language="text")
    a, b = st.columns(2, gap="medium")
    a.image(_preview(img), caption=f"Original — {w}×{h}", width="stretch")
    b.image(_preview(out), caption=f"Résultat — {out.size[0]}×{out.size[1]}", width="stretch")
    d1, d2, _ = st.columns([1, 1, 3])
    stem = li.name.rsplit(".", 1)[0]
    d1.download_button(
        "PNG (sans perte)",
        encode(out, "PNG"),
        f"{stem}_transforme.png",
        "image/png",
        icon=":material/download:",
        on_click="ignore",
    )
    d2.download_button(
        "JPEG (qualité 92)",
        encode(out, "JPEG"),
        f"{stem}_transforme.jpg",
        "image/jpeg",
        icon=":material/download:",
        on_click="ignore",
    )
    st.caption("Les fichiers exportés ne contiennent aucune métadonnée (EXIF, GPS).")


def _tab_zoom(li: LoadedImage) -> None:
    img = to_rgb(li.image)
    st.markdown("##### Exploration libre")
    st.caption("Sélectionnez une zone à la souris pour zoomer ; double-cliquez pour revenir à la vue entière.")
    view = thumbnail(img, 2400)
    fig = go.Figure(go.Image(z=np.asarray(view), hovertemplate="x %{x}, y %{y}<br>RGB %{z}<extra></extra>"))
    fig.update_layout(
        margin=dict(l=0, r=0, t=8, b=0),
        dragmode="zoom",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x"),
    )
    show_chart(fig, height=520)

    st.markdown("##### Zoom sur une région")
    sr = available_sr_models()
    methods = list(RESAMPLING) + list(sr)
    c1, c2, c3, c4 = st.columns(4)
    cx = c1.slider("Centre horizontal (%)", 0, 100, 50, key="zm_cx")
    cy = c2.slider("Centre vertical (%)", 0, 100, 50, key="zm_cy")
    factor = c3.select_slider("Facteur", [1.5, 2, 3, 4, 6, 8, 12, 16], value=4, key="zm_f")
    method = c4.selectbox("Interpolation", methods, index=3, key="zm_method")
    zoomed, box = zoom(img, cx, cy, float(factor), method)
    a, b = st.columns([2, 3], gap="medium")
    a.image(_preview(draw_box(img, box)), caption="Zone sélectionnée", width="stretch")
    b.image(zoomed, caption=f"×{factor} — {zoomed.size[0]}×{zoomed.size[1]} px — {method}", width="stretch")
    st.download_button(
        "Télécharger la région agrandie (PNG)",
        encode(zoomed, "PNG"),
        "zoom.png",
        "image/png",
        icon=":material/download:",
        on_click="ignore",
    )
    if not sr:
        st.caption(
            ":material/info: Super-résolution par IA (FSRCNN, ESPCN, EDSR…) : lancez "
            "`python scripts/download_models.py` pour l'activer dans ce menu. « Plus proche voisin » "
            "montre les pixels réels ; Lanczos donne le rendu le plus doux."
        )
    else:
        st.caption(
            ":material/warning: La super-résolution IA invente des détails plausibles : "
            "parfait pour l'affichage, à proscrire comme preuve."
        )


def _tab_quality(li: LoadedImage, raw: bytes) -> None:
    before = sharpness_report(li.image)
    d = before.as_dict()
    color, icon = {
        "Nette": ("green", ":material/check_circle:"),
        "Légèrement flou": ("orange", ":material/blur_on:"),
    }.get(before.verdict, ("red", ":material/blur_on:"))
    st.badge(f"Diagnostic : {before.verdict}", icon=icon, color=color)
    m = st.columns(4)
    m[0].metric("Netteté (LoG)", d["Netteté (variance du LoG)"], help="< 10 flou marqué, < 18 léger flou.")
    m[1].metric("Bruit σ", d["Bruit estimé (σ, 0-255)"], help="> 3 : bruit visible.")
    m[2].metric("Contraste", d["Contraste (écart-type)"])
    m[3].metric("Luminosité", d["Luminosité moyenne"])

    mode = st.segmented_control("Mode", ["Automatique", "Manuel"], default="Automatique", key="q_mode")
    params: dict[str, object] = {"mode": "auto" if mode != "Manuel" else "manual"}
    if mode == "Manuel":
        sr = available_sr_models()
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            params["wb"] = st.checkbox("Balance des blancs auto", key="q_wb")
            params["denoise"] = st.slider(
                "Débruitage (0 = non)", 0, 20, 4, key="q_dn", help="NL-means. Trop fort : effet « aquarelle »."
            )
            params["clahe"] = st.slider("Contraste local CLAHE (0 = non)", 0.0, 4.0, 0.0, 0.5, key="q_clahe")
        with c2:
            params["deblur"] = st.selectbox(
                "Défloutage",
                ["aucune", "gaussien", "mouvement"],
                index=1,
                key="q_deblur",
                format_func={
                    "aucune": "Aucun",
                    "gaussien": "Mise au point (gaussien)",
                    "mouvement": "Bougé (mouvement)",
                }.get,
            )
            params["psf_size"] = st.slider(
                "Intensité du flou à corriger",
                0.5,
                15.0,
                2.0,
                0.1,
                key="q_psf",
                help="σ pour le gaussien, longueur (px) pour le bougé.",
            )
            params["psf_angle"] = st.slider(
                "Angle du bougé (°)", 0, 180, 0, key="q_angle", disabled=params["deblur"] != "mouvement"
            )
            params["iterations"] = st.slider(
                "Itérations", 1, 60, 10, key="q_iter", help="Plus = plus net mais plus de halos."
            )
        with c3:
            params["sharpen"] = st.slider("Accentuation", 0.0, 2.0, 0.0, 0.1, key="q_sharp")
            params["sharpen_radius"] = st.slider("Rayon d'accentuation", 0.5, 5.0, 1.5, 0.5, key="q_sharp_r")
            params["scale"] = st.select_slider("Agrandissement", [1, 1.5, 2, 3, 4], value=1, key="q_scale")
            params["scale_method"] = st.selectbox(
                "Méthode d'agrandissement", list(RESAMPLING)[1:] + list(sr), index=2, key="q_scale_method"
            )
    full_res = st.toggle(
        f"Pleine résolution (sinon copie ≤ {PROCESS_MAX_SIDE} px, plus rapide)",
        key="q_full",
        disabled=max(li.image.size) <= PROCESS_MAX_SIDE,
    )
    key = (hashlib.sha1(raw).hexdigest(), tuple(sorted(params.items())), full_res)
    if st.button("Améliorer l'image", type="primary", icon=":material/auto_fix_high:", key="q_run"):
        st.session_state["q_last"] = key
    if st.session_state.get("q_last") != key:
        st.caption(
            "Ordre appliqué : balance des blancs → débruitage → défloutage → accentuation → contraste → agrandissement. "
            "Débruiter avant de déflouter évite d'amplifier le bruit."
        )
        return
    out, steps = _enhance(raw, li.name, tuple(sorted(params.items())), full_res)
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))

    ref = to_rgb(li.image) if out.size == li.image.size else to_rgb(li.image).resize(out.size, Image.Resampling.LANCZOS)
    pos = st.slider("Comparateur : glissez le rideau (gauche = avant, droite = après)", 0, 100, 50, key="q_curtain")
    st.image(_preview(side_by_side_compare(ref, out, pos)), width="stretch")

    after = sharpness_report(out)
    rows = []
    for (k, v0), v1 in zip(before.as_dict().items(), after.as_dict().values(), strict=True):
        if isinstance(v0, str):
            rows.append({"mesure": k, "avant": v0, "après": v1, "variation": ""})
        else:
            rows.append(
                {
                    "mesure": k,
                    "avant": f"{v0:g}",
                    "après": f"{v1:g}",
                    "variation": f"{100 * (v1 - v0) / v0:+.0f} %" if v0 else "",
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Lecture : une hausse de l'énergie des contours (Tenengrad) avec un bruit stable ou en baisse indique "
        "un vrai gain de netteté. Aucun algorithme ne recrée une information réellement perdue."
    )
    stem = li.name.rsplit(".", 1)[0]
    st.download_button(
        "Télécharger l'image améliorée (PNG)",
        encode(out, "PNG"),
        f"{stem}_ameliore.png",
        "image/png",
        icon=":material/download:",
        on_click="ignore",
    )


VERDICT_STYLE = {
    "ia": (st.error, ":material/smart_toy:"),
    "retouche": (st.error, ":material/content_cut:"),
    "retouche_possible": (st.warning, ":material/edit:"),
    "incertain": (st.info, ":material/help:"),
    "aucun": (st.info, ":material/verified:"),
}


def _tab_authenticity(li: LoadedImage, raw: bytes) -> None:
    res = _forensics(raw, li.name)
    level, sentence = res["verdict"]
    show, icon = VERDICT_STYLE[level]
    show(f"**{sentence}**", icon=icon)
    st.caption(
        "Ces analyses fournissent des **indices**, pas des preuves : aucun outil ne détecte de façon fiable "
        "toutes les images générées ou retouchées. Croisez toujours plusieurs indices et le contexte (source, date)."
    )

    signals: list[fx.Signal] = res["signals"]
    if signals:
        st.dataframe(
            pd.DataFrame(
                [
                    {"catégorie": s.category.value, "force": s.strength.value, "indice": s.title, "détail": s.detail}
                    for s in signals
                ]
            ),
            hide_index=True,
            column_config={"détail": st.column_config.TextColumn(width="large")},
        )

    ela, noise, spectrum, clones = res["ela"], res["noise"], res["spectrum"], res["clones"]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("##### Zones dupliquées (copier-coller)")
        st.image(
            _preview(clones.image),
            width="stretch",
            caption=f"{clones.n_clusters} groupe(s) de points au même déplacement — {clones.n_matches} paire(s)",
        )
        st.markdown("##### Analyse du niveau d'erreur (ELA)")
        st.image(
            _preview(ela.image),
            width="stretch",
            caption=f"Erreur moyenne {ela.mean_error:.2f} — rapport zones chaudes {ela.hotspot_ratio:.1f}",
        )
    with c2:
        st.markdown("##### Carte du bruit local")
        st.image(
            _preview(noise.heatmap), width="stretch", caption=f"Hétérogénéité {noise.inconsistency:.2f} (indice si > 1,5)"
        )
        st.markdown("##### Spectre de Fourier")
        st.image(
            spectrum.image, width="stretch", caption=f"Score de pics périodiques {spectrum.peak_score:.1f} (indice si > 5)"
        )

    with st.expander("Comment lire ces analyses ?", icon=":material/school:"):
        st.markdown(
            """
- **Métadonnées** — indices *forts* quand ils existent : paramètres Stable Diffusion/ComfyUI dans un PNG,
  champ IPTC `trainedAlgorithmicMedia`, manifeste **C2PA / Content Credentials** (vérifiable sur
  [contentcredentials.org/verify](https://contentcredentials.org/verify)), logiciel déclaré. Leur absence ne prouve rien.
- **Copier-coller** — des dizaines de points SIFT partageant le même déplacement trahissent une zone clonée.
  Faux positifs possibles sur motifs répétitifs (carrelage, façades).
- **ELA** — l'image est ré-enregistrée en JPEG ; une zone collée/retouchée réagit souvent différemment.
  Les bords nets et le texte « brillent » aussi : comparez des zones de même nature.
- **Bruit local** — une photo a un bruit de capteur homogène ; un collage peut créer une zone plus lisse ou plus bruitée.
- **Spectre** — certains générateurs laissent des motifs périodiques (points brillants réguliers hors des axes).
- **Limites** — une capture d'écran, une recompression ou un redimensionnement effacent la plupart des traces.
  Les détecteurs « IA » par réseau de neurones existent mais se trompent souvent sur des images hors de leur
  domaine d'entraînement : ils ne sont pas intégrés ici pour ne pas donner une fausse certitude.
"""
        )


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def render() -> None:
    page_header(
        "Analyse d'images",
        "Métadonnées, transformations, zoom, amélioration de la qualité et authenticité.",
        ":material/image:",
    )
    store = _source_panel()
    if not store:
        empty_state(
            "Importez une ou plusieurs images, ou chargez les exemples (photo nette, photo floue, "
            "photo retouchée par copier-coller).",
            ":material/add_photo_alternate:",
        )
        return
    _batch_overview(store)
    names = list(store)
    default = st.session_state.get("img_selected")
    name = st.selectbox("Image analysée", names, index=names.index(default) if default in names else 0, key="img_selected")
    raw = store[name]
    try:
        li = _loaded(raw, name)
    except AnalysisError as exc:
        st.error(str(exc), icon=":material/broken_image:")
        return
    tabs = st.tabs(["Aperçu & métadonnées", "Transformations", "Zoom", "Qualité & amélioration", "Authenticité"])
    with tabs[0]:
        safe_run(_tab_overview)(li)
    with tabs[1]:
        safe_run(_tab_transform)(li)
    with tabs[2]:
        safe_run(_tab_zoom)(li)
    with tabs[3]:
        safe_run(_tab_quality)(li, raw)
    with tabs[4]:
        safe_run(_tab_authenticity)(li, raw)
