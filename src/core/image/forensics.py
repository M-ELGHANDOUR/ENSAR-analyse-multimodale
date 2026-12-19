"""Analyse d'authenticité : indices de génération IA et de retouche.

AVERTISSEMENT MÉTHODOLOGIQUE (affiché dans l'application)
Il n'existe aucun détecteur universel fiable « réel / IA / Photoshop ». Ce module réunit
des INDICES indépendants, chacun avec sa force probante :

- Forts : traces explicites laissées par les outils (paramètres Stable Diffusion/ComfyUI,
  champ IPTC « trainedAlgorithmicMedia », manifeste C2PA « Content Credentials »,
  logiciel de retouche déclaré). Ils peuvent être effacés, rarement fabriqués par erreur.
- Moyens : zones clonées (copier-coller) détectées géométriquement.
- Faibles : statistiques de compression (ELA), incohérences de bruit, pics spectraux,
  dimensions typiques des générateurs. À interpréter, jamais seuls.

L'absence d'indice NE PROUVE PAS l'authenticité (une capture d'écran ou un passage
sur un réseau social efface la plupart des traces).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from enum import StrEnum

import cv2
import numpy as np
from PIL import Image

from src.core.image.io import LoadedImage, pil_to_gray, to_rgb
from src.core.image.metadata import ImageMetadata
from src.core.utils import timed


class Category(StrEnum):
    AI = "Génération IA"
    EDIT = "Retouche"
    CAMERA = "Origine appareil"
    INFO = "Information"


class Strength(StrEnum):
    STRONG = "fort"
    MEDIUM = "moyen"
    WEAK = "faible"


@dataclass(frozen=True, slots=True)
class Signal:
    category: Category
    strength: Strength
    title: str
    detail: str


AI_TOOLS = (
    "stable diffusion",
    "stablediffusion",
    "sdxl",
    "midjourney",
    "dall-e",
    "dall·e",
    "dalle",
    "openai",
    "chatgpt",
    "gpt-4o",
    "firefly",
    "imagen",
    "gemini",
    "flux",
    "comfyui",
    "automatic1111",
    "invokeai",
    "novelai",
    "leonardo",
    "ideogram",
    "runway",
    "dreamstudio",
    "nightcafe",
    "bing image creator",
    "craiyon",
    "fooocus",
    "playground",
    "krea",
    "recraft",
    "grok",
)
EDIT_TOOLS = (
    "photoshop",
    "lightroom",
    "gimp",
    "affinity",
    "pixelmator",
    "snapseed",
    "canva",
    "picsart",
    "facetune",
    "paint.net",
    "capture one",
    "darktable",
    "luminar",
    "photopea",
    "fotor",
    "polarr",
    "vsco",
    "meitu",
    "photoscape",
    "corel",
    "acdsee",
    "pixlr",
    "opencv",
    "imagemagick",
)
AI_DIMENSIONS = {
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1024, 1792),
    (1792, 1024),
    (1344, 768),
    (768, 1344),
    (1152, 896),
    (896, 1152),
    (1216, 832),
    (832, 1216),
    (1536, 640),
    (640, 1536),
    (1536, 1024),
    (1024, 1536),
    (2048, 2048),
}


def _find(haystack: str, needles: tuple[str, ...]) -> list[str]:
    low = haystack.lower()
    return sorted({n for n in needles if re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", low)})


# --------------------------------------------------------------------------- #
# 1. Métadonnées
# --------------------------------------------------------------------------- #
def metadata_signals(loaded: LoadedImage, meta: ImageMetadata) -> list[Signal]:
    signals: list[Signal] = []
    exif, raw = meta.exif, loaded.raw

    # Paramètres de génération dans les blocs texte PNG.
    chunks = meta.text_chunks
    if "parameters" in chunks and re.search(r"Steps:|Sampler:|CFG scale|Seed:", chunks["parameters"]):
        signals.append(
            Signal(
                Category.AI,
                Strength.STRONG,
                "Paramètres Stable Diffusion",
                "Bloc PNG « parameters » (prompt, sampler, seed…) écrit par AUTOMATIC1111/Forge.",
            )
        )
    if {"prompt", "workflow"} & set(chunks):
        signals.append(
            Signal(
                Category.AI,
                Strength.STRONG,
                "Graphe ComfyUI",
                "Blocs PNG « prompt »/« workflow » : image produite par ComfyUI.",
            )
        )
    for key in ("Dream", "sd-metadata", "invokeai_metadata", "generation_data", "Comment"):
        if key in chunks and _find(chunks[key], AI_TOOLS):
            signals.append(
                Signal(
                    Category.AI,
                    Strength.STRONG,
                    f"Métadonnée « {key} »",
                    f"Mentionne : {', '.join(_find(chunks[key], AI_TOOLS))}.",
                )
            )

    # Logiciel déclaré (EXIF Software / XMP CreatorTool).
    declared = " | ".join(
        filter(
            None,
            [exif.get("Software", ""), exif.get("ProcessingSoftware", ""), exif.get("HostComputer", ""), meta.xmp or ""],
        )
    )
    if ai := _find(declared, AI_TOOLS):
        signals.append(
            Signal(
                Category.AI, Strength.STRONG, "Outil de génération déclaré", f"Métadonnées mentionnant : {', '.join(ai)}."
            )
        )
    if edit := _find(declared, EDIT_TOOLS):
        signals.append(
            Signal(
                Category.EDIT,
                Strength.MEDIUM,
                "Logiciel de traitement déclaré",
                f"{', '.join(edit)}. Un simple export suffit à écrire ce champ : "
                "cela prouve un passage dans le logiciel, pas une falsification.",
            )
        )

    # IPTC Digital Source Type (norme IPTC 2023 pour les médias générés).
    xmp = meta.xmp or ""
    if re.search(r"trainedAlgorithmicMedia", xmp + raw[:2_000_000].decode("latin-1"), re.IGNORECASE):
        composite = "compositeWithTrainedAlgorithmicMedia" in xmp
        signals.append(
            Signal(
                Category.AI,
                Strength.STRONG,
                "IPTC : média généré par IA",
                "DigitalSourceType = "
                + ("composite avec IA (retouche générative)" if composite else "trainedAlgorithmicMedia (génération IA)"),
            )
        )
    if re.search(r"photoshop:History|xmpMM:History|stEvt:softwareAgent", xmp):
        agents = sorted(set(re.findall(r'softwareAgent="([^"]+)"', xmp)))[:5]
        signals.append(
            Signal(
                Category.EDIT,
                Strength.MEDIUM,
                "Historique d'édition XMP",
                "Le fichier contient un historique d'enregistrements" + (f" ({'; '.join(agents)})" if agents else "") + ".",
            )
        )

    # C2PA / Content Credentials (boîtes JUMBF).
    if b"c2pa" in raw and (b"jumb" in raw or b"jumd" in raw):
        detail = "Manifeste « Content Credentials » présent : vérifiez-le sur contentcredentials.org/verify."
        if b"trainedAlgorithmicMedia" in raw:
            signals.append(Signal(Category.AI, Strength.STRONG, "C2PA : contenu généré par IA", detail))
        else:
            signals.append(Signal(Category.INFO, Strength.MEDIUM, "Manifeste C2PA présent", detail))

    # Appareil photo.
    make, model = exif.get("Make", "").strip(), exif.get("Model", "").strip()
    if make or model:
        extra = [
            f"{k} = {exif[k]}"
            for k in ("DateTimeOriginal", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength", "LensModel")
            if k in exif
        ]
        strength = Strength.MEDIUM if len(extra) >= 3 else Strength.WEAK
        signals.append(
            Signal(
                Category.CAMERA,
                strength,
                f"Appareil : {make} {model}".strip(),
                ("; ".join(extra) or "Peu de paramètres de prise de vue.") + " (Ces champs se falsifient facilement.)",
            )
        )
        if "DateTime" in exif and "DateTimeOriginal" in exif and exif["DateTime"] != exif["DateTimeOriginal"]:
            signals.append(
                Signal(
                    Category.EDIT,
                    Strength.WEAK,
                    "Date de modification ≠ date de prise de vue",
                    f"Prise : {exif['DateTimeOriginal']} — modifiée : {exif['DateTime']}.",
                )
            )
    elif not exif:
        signals.append(
            Signal(
                Category.INFO,
                Strength.WEAK,
                "Aucune métadonnée EXIF",
                "Fréquent après capture d'écran, réseaux sociaux, messageries ou génération IA. Non concluant.",
            )
        )

    if tuple(loaded.image.size) in AI_DIMENSIONS and not (make or model):
        signals.append(
            Signal(
                Category.AI,
                Strength.WEAK,
                "Dimensions typiques d'un générateur",
                f"{loaded.image.size[0]}×{loaded.image.size[1]} px, sans données d'appareil.",
            )
        )
    return signals


# --------------------------------------------------------------------------- #
# 2. Analyse du niveau d'erreur (ELA)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ELAResult:
    image: Image.Image
    mean_error: float
    hotspot_ratio: float  # écart entre les blocs les plus « chauds » et la médiane


def error_level_analysis(img: Image.Image, quality: int = 90, max_side: int = 1600) -> ELAResult:
    """Ré-enregistre en JPEG et amplifie la différence. Zones collées/retouchées : niveau d'erreur différent."""
    rgb = to_rgb(img)
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    resaved = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    diff = cv2.absdiff(np.asarray(rgb), np.asarray(resaved)).max(axis=2).astype(np.float32)
    scale = 255.0 / max(np.percentile(diff, 99.5), 1.0)
    vis = cv2.applyColorMap(np.clip(diff * scale, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    blocks = _block_means(diff, 32)
    ratio = float(np.percentile(blocks, 99) / max(np.median(blocks), 0.5))
    return ELAResult(Image.fromarray(vis[:, :, ::-1]), float(diff.mean()), ratio)


def _block_means(arr: np.ndarray, block: int) -> np.ndarray:
    h, w = (arr.shape[0] // block) * block, (arr.shape[1] // block) * block
    if h == 0 or w == 0:
        return np.array([arr.mean()])
    return arr[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


# --------------------------------------------------------------------------- #
# 3. Carte de bruit local
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class NoiseResult:
    heatmap: Image.Image
    inconsistency: float  # dispersion robuste du bruit entre blocs (MAD / médiane)


def noise_map(img: Image.Image, block: int = 32, max_side: int = 1600) -> NoiseResult:
    gray = pil_to_gray(img)
    h, w = gray.shape
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)
    local = _block_means(np.abs(residual), block)
    med = float(np.median(local))
    mad = float(np.median(np.abs(local - med)))
    norm = np.clip(local / max(np.percentile(local, 99), 1e-3) * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(
        cv2.resize(norm, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS
    )
    return NoiseResult(Image.fromarray(heat[:, :, ::-1]), mad / max(med, 1e-3))


# --------------------------------------------------------------------------- #
# 4. Spectre de Fourier
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SpectrumResult:
    image: Image.Image
    peak_score: float  # pics périodiques hors grille JPEG (artefacts de suréchantillonnage)


def fourier_spectrum(img: Image.Image, size: int = 512) -> SpectrumResult:
    gray = pil_to_gray(img).astype(np.float32)
    h, w = gray.shape
    side = min(h, w, 1024)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = gray[y0 : y0 + side, x0 : x0 + side]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) if side != size else crop
    crop = crop - crop.mean()
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(crop * window))))
    vis = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Pics : écart au fond local (filtre médian), en excluant le centre et la grille 8×8 du JPEG.
    background = cv2.medianBlur(vis, 9).astype(np.float32)
    excess = vis.astype(np.float32) - background
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    mask = r > size * 0.08
    for k in range(1, 8):
        for coord in (yy, xx):
            mask &= np.abs(coord - size / 2 - k * size / 8) > 3
            mask &= np.abs(coord - size / 2 + k * size / 8) > 3
        mask &= np.abs(yy - size / 2) > 2
        mask &= np.abs(xx - size / 2) > 2
    peaks = excess[mask]
    peak_score = float((peaks > 40).mean() * 1000) if peaks.size else 0.0
    return SpectrumResult(Image.fromarray(cv2.applyColorMap(vis, cv2.COLORMAP_MAGMA)[:, :, ::-1]), peak_score)


# --------------------------------------------------------------------------- #
# 5. Détection de copier-coller (copy-move)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class CopyMoveResult:
    image: Image.Image
    n_matches: int
    n_clusters: int


@timed
def copy_move_detection(
    img: Image.Image, work_side: int = 1200, min_distance: int = 40, min_cluster: int = 10, max_features: int = 12000
) -> CopyMoveResult:
    """Points SIFT appariés à l'intérieur de la même image, regroupés par vecteur de déplacement.
    Beaucoup de paires partageant le même déplacement = région dupliquée (copier-coller).

    Réglages validés sur les exemples : seuil de contraste SIFT bas (0,01) et image ramenée à
    ~1200 px de côté (sur-échantillonnée si plus petite) pour trouver des points dans les zones
    peu texturées."""
    rgb = to_rgb(img)
    scale = work_side / max(rgb.size)
    work = rgb.resize(
        (round(rgb.width * scale), round(rgb.height * scale)),
        Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.LANCZOS,
    )
    gray = np.asarray(work.convert("L"))
    sift = cv2.SIFT_create(nfeatures=max_features, contrastThreshold=0.01)
    kps, desc = sift.detectAndCompute(gray, None)
    vis = np.asarray(work).copy()
    if desc is None or len(kps) < 10:
        return CopyMoveResult(work, 0, 0)
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    clusters: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for matches in flann.knnMatch(desc, desc, k=3):
        if len(matches) < 3:
            continue
        # matches[0] = le point lui-même ; test du ratio de Lowe entre le 2e et le 3e voisin.
        m, n = matches[1], matches[2]
        if m.distance >= 0.6 * n.distance:
            continue
        p1, p2 = np.array(kps[m.queryIdx].pt), np.array(kps[m.trainIdx].pt)
        if np.linalg.norm(p1 - p2) <= min_distance * max(scale, 1):
            continue
        if p1[0] > p2[0]:
            p1, p2 = p2, p1
        key = tuple(np.round((p2 - p1) / scale / 10).astype(int))
        clusters.setdefault(key, []).append((p1, p2))
    kept = [c for c in clusters.values() if len(c) >= min_cluster]
    n_matches = sum(len(c) for c in kept) // 2
    thickness = max(1, round(work_side / 600))
    for cluster in kept:
        for p1, p2 in cluster:
            a, b = tuple(map(int, p1)), tuple(map(int, p2))
            cv2.line(vis, a, b, (244, 114, 48), thickness, cv2.LINE_AA)
            cv2.circle(vis, a, 2 + thickness, (37, 125, 224), -1, cv2.LINE_AA)
            cv2.circle(vis, b, 2 + thickness, (37, 125, 224), -1, cv2.LINE_AA)
    return CopyMoveResult(Image.fromarray(vis), n_matches, len(kept))


# --------------------------------------------------------------------------- #
# Synthèse
# --------------------------------------------------------------------------- #
def signal_from_analyses(
    ela: ELAResult, noise: NoiseResult, spectrum: SpectrumResult, copy_move: CopyMoveResult, is_jpeg: bool
) -> list[Signal]:
    signals: list[Signal] = []
    if copy_move.n_clusters:
        strength = Strength.STRONG if copy_move.n_matches >= 40 else Strength.MEDIUM
        signals.append(
            Signal(
                Category.EDIT,
                strength,
                "Zones dupliquées (copier-coller)",
                f"{copy_move.n_clusters} groupe(s), {copy_move.n_matches} paires de points au même "
                "déplacement. Attention aux motifs naturellement répétitifs (carrelage, façades).",
            )
        )
    if is_jpeg and ela.hotspot_ratio > 6:
        signals.append(
            Signal(
                Category.EDIT,
                Strength.WEAK,
                "ELA : zones à niveau d'erreur atypique",
                f"Rapport bloc max / médiane = {ela.hotspot_ratio:.1f}. "
                "Les contours nets et textes réagissent aussi : comparez avec la carte.",
            )
        )
    if noise.inconsistency > 1.5:
        signals.append(
            Signal(
                Category.EDIT,
                Strength.WEAK,
                "Bruit hétérogène entre régions",
                f"Dispersion robuste = {noise.inconsistency:.2f}. Peut signaler un collage "
                "(ou simplement des zones floues/lisses comme le ciel).",
            )
        )
    if spectrum.peak_score > 5:
        signals.append(
            Signal(
                Category.AI,
                Strength.WEAK,
                "Pics périodiques dans le spectre",
                f"Score = {spectrum.peak_score:.1f}. Certains générateurs laissent des motifs "
                "de suréchantillonnage ; un redimensionnement ou une trame aussi.",
            )
        )
    return signals


def verdict(signals: list[Signal]) -> tuple[str, str]:
    """(niveau, phrase) — prudente par construction."""

    def has(cat: Category, *strengths: Strength) -> bool:
        return any(s.category == cat and s.strength in strengths for s in signals)

    if has(Category.AI, Strength.STRONG):
        return "ia", "Indices forts de contenu généré (ou modifié) par IA."
    if has(Category.EDIT, Strength.STRONG):
        return "retouche", "Indices forts de retouche locale."
    if has(Category.EDIT, Strength.MEDIUM):
        return "retouche_possible", "Passage dans un logiciel de traitement ou retouche possible."
    if has(Category.AI, Strength.WEAK) or has(Category.EDIT, Strength.WEAK):
        return "incertain", "Quelques indices faibles : rien de concluant, une vérification humaine s'impose."
    return "aucun", "Aucun indice détecté. Cela ne prouve pas que l'image est authentique."
