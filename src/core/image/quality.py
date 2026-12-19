"""Netteté, bruit, amélioration de qualité, zoom et super-résolution.

Rappel honnête : aucun algorithme ne recrée une information réellement perdue.
- La déconvolution (Richardson-Lucy) inverse un flou *modélisé* (mise au point, bougé) :
  efficace si le modèle de flou est proche de la réalité, sinon elle crée des halos.
- La super-résolution par réseau de neurones *invente* des détails plausibles :
  idéal pour l'affichage, à proscrire comme preuve (enquête, expertise).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.config import MODELS_DIR
from src.core.image.io import bgr_to_pil, pil_to_bgr, pil_to_gray, to_rgb
from src.core.image.transforms import RESAMPLING, clahe
from src.core.utils import timed

_ANALYSIS_SIDE = 1024  # les métriques sont calculées à échelle fixe pour être comparables


# --------------------------------------------------------------------------- #
# Diagnostic
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SharpnessReport:
    sharpness: float  # variance du Laplacien de Gaussienne (σ = 1), robuste au bruit
    tenengrad: float
    noise_sigma: float
    contrast: float
    brightness: float
    verdict: str

    # Seuils calibrés sur des images nettes / floutées (σ = 2) / bruitées (σ = 5 et 10) : cf. tests.
    BLUR_STRONG: ClassVar[float] = 10.0
    BLUR_LIGHT: ClassVar[float] = 18.0

    @property
    def is_blurry(self) -> bool:
        return self.sharpness < self.BLUR_LIGHT

    def as_dict(self) -> dict[str, float | str]:
        return {
            "Netteté (variance du LoG)": round(self.sharpness, 1),
            "Énergie des gradients (Tenengrad)": round(self.tenengrad, 1),
            "Bruit estimé (σ, 0-255)": round(self.noise_sigma, 2),
            "Contraste (écart-type)": round(self.contrast, 1),
            "Luminosité moyenne": round(self.brightness, 1),
            "Diagnostic": self.verdict,
        }


def _analysis_gray(img: Image.Image) -> np.ndarray:
    gray = pil_to_gray(img)
    h, w = gray.shape
    scale = _ANALYSIS_SIDE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)


def estimate_noise(gray: np.ndarray, flat_percentile: float = 50) -> float:
    """Écart-type du bruit : méthode d'Immerkær (1996) restreinte aux zones plates
    (gradient sous la médiane), pour ne pas confondre texture et bruit (Tai & Yang, 2008)."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    g = gray.astype(np.float64)
    response = np.abs(cv2.filter2D(g, -1, _IMMERKAER_KERNEL))[1:-1, 1:-1]
    magnitude = np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3))[1:-1, 1:-1]
    flat = magnitude <= np.percentile(magnitude, flat_percentile)
    return float(np.sqrt(np.pi / 2) * response[flat].mean() / 6) if flat.any() else 0.0


def sharpness_report(img: Image.Image) -> SharpnessReport:
    gray = _analysis_gray(img)
    smoothed = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharpness = float(cv2.Laplacian(smoothed, cv2.CV_64F).var())
    gx = cv2.Sobel(smoothed, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smoothed, cv2.CV_64F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx**2 + gy**2))
    if sharpness < SharpnessReport.BLUR_STRONG:
        verdict = "Flou marqué probable"
    elif sharpness < SharpnessReport.BLUR_LIGHT:
        verdict = "Légèrement flou"
    else:
        verdict = "Nette"
    return SharpnessReport(sharpness, tenengrad, estimate_noise(gray), float(gray.std()), float(gray.mean()), verdict)


# --------------------------------------------------------------------------- #
# Briques d'amélioration (toutes travaillent en uint8 via OpenCV)
# --------------------------------------------------------------------------- #
def denoise(img: Image.Image, strength: float | None = None) -> Image.Image:
    """Moyennes non locales (NL-means). Force auto déduite du bruit estimé."""
    bgr = pil_to_bgr(img)
    if strength is None:
        strength = float(np.clip(sharpness_report(img).noise_sigma * 1.3, 3, 20))
    out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
    return bgr_to_pil(out)


def unsharp_mask(img: Image.Image, radius: float = 1.5, amount: float = 0.8) -> Image.Image:
    """Accentuation sur la luminance uniquement (évite les franges colorées)."""
    ycc = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2YCrCb)
    y = ycc[..., 0]
    blurred = cv2.GaussianBlur(y, (0, 0), radius)
    ycc[..., 0] = cv2.addWeighted(y, 1 + amount, blurred, -amount, 0)
    return bgr_to_pil(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))


def make_psf(kind: str = "gaussien", size: float = 1.5, angle: float = 0.0) -> np.ndarray:
    """Fonction d'étalement du point : flou de mise au point (gaussien) ou de bougé (mouvement)."""
    if kind == "mouvement":
        length = max(3, round(size))
        k = np.zeros((length, length), np.float32)
        k[length // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
        k = cv2.warpAffine(k, rot, (length, length))
    else:
        radius = max(1, int(np.ceil(3 * size)))
        g = cv2.getGaussianKernel(2 * radius + 1, size)
        k = (g @ g.T).astype(np.float32)
    return k / k.sum()


@timed
def richardson_lucy(img: Image.Image, psf: np.ndarray, iterations: int = 15) -> Image.Image:
    """Déconvolution de Richardson-Lucy sur la luminance (implémentation OpenCV, rapide)."""
    ycc = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2YCrCb)
    observed = ycc[..., 0].astype(np.float32) / 255.0 + 1e-4
    estimate = observed.copy()
    psf_flip = psf[::-1, ::-1].copy()
    for _ in range(iterations):
        conv = cv2.filter2D(estimate, -1, psf, borderType=cv2.BORDER_REFLECT)
        ratio = observed / np.maximum(conv, 1e-4)
        estimate *= cv2.filter2D(ratio, -1, psf_flip, borderType=cv2.BORDER_REFLECT)
        np.clip(estimate, 0, 1, out=estimate)
    ycc[..., 0] = np.clip(estimate * 255.0, 0, 255).astype(np.uint8)
    return bgr_to_pil(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR))


def gray_world_white_balance(img: Image.Image) -> Image.Image:
    arr = np.asarray(to_rgb(img)).astype(np.float32)
    means = arr.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-3)
    return Image.fromarray(np.clip(arr * gains, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# Amélioration automatique pilotée par le diagnostic
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class EnhancementResult:
    image: Image.Image
    steps: list[str] = field(default_factory=list)
    before: SharpnessReport | None = None
    after: SharpnessReport | None = None


@timed
def auto_enhance(img: Image.Image) -> EnhancementResult:
    """Choisit les traitements à partir des mesures (bruit, netteté, contraste).

    Ordre standard : débruiter AVANT de déconvoluer (la déconvolution amplifie le bruit),
    débruitage léger (un débruitage fort donne un effet « aquarelle »), peu d'itérations."""
    img = to_rgb(img)
    before = sharpness_report(img)
    out, steps = img, []
    blurry = before.is_blurry
    if before.noise_sigma > 3.0 or blurry:
        h = float(np.clip(before.noise_sigma * 1.5, 3.0, 8.0)) if before.noise_sigma > 3.0 else 4.0
        out = denoise(out, h)
        steps.append(f"Débruitage NL-means léger (h = {h:.1f} ; bruit estimé σ = {before.noise_sigma:.1f})")
    if blurry:
        sigma = 2.2 if before.sharpness < SharpnessReport.BLUR_STRONG else 1.6
        out = richardson_lucy(out, make_psf("gaussien", sigma), iterations=10)
        steps.append(f"Déconvolution Richardson-Lucy (PSF gaussienne σ = {sigma}, 10 itérations)")
    if before.contrast < 25:
        out = clahe(out, clip_limit=1.5)
        steps.append(f"Égalisation CLAHE douce (contraste = {before.contrast:.0f} < 25)")
    if not steps:
        out = unsharp_mask(out, radius=1.0, amount=0.3)
        steps.append("Image déjà correcte : accentuation très légère uniquement")
    return EnhancementResult(out, steps, before, sharpness_report(out))


# --------------------------------------------------------------------------- #
# Zoom & super-résolution
# --------------------------------------------------------------------------- #
SR_ALGOS = {"edsr": "EDSR", "espcn": "ESPCN", "fsrcnn": "FSRCNN", "lapsrn": "LapSRN"}


def available_sr_models(models_dir: Path = MODELS_DIR) -> dict[str, tuple[str, int, Path]]:
    """Modèles OpenCV dnn_superres présents (ex. `FSRCNN_x4.pb`). Voir scripts/download_models.py."""
    if not hasattr(cv2, "dnn_superres"):
        return {}
    found = {}
    for path in sorted(models_dir.glob("*_x[2348].pb")):
        algo, scale = path.stem.split("_x")
        if algo.lower() in SR_ALGOS:
            found[f"{SR_ALGOS[algo.lower()]} ×{scale} (IA)"] = (algo.lower(), int(scale), path)
    return found


@timed
def super_resolve(img: Image.Image, algo: str, scale: int, model_path: Path) -> Image.Image:
    sr = cv2.dnn_superres.DnnSuperResImpl_create()
    sr.readModel(str(model_path))
    sr.setModel(algo, scale)
    return bgr_to_pil(sr.upsample(pil_to_bgr(img)))


def upscale(img: Image.Image, factor: float, method: str) -> Image.Image:
    w, h = img.size
    sr_models = available_sr_models()
    if method in sr_models:
        algo, scale, path = sr_models[method]
        out = super_resolve(img, algo, scale, path)
        target = (round(w * factor), round(h * factor))
        return out if out.size == target else out.resize(target, Image.Resampling.LANCZOS)
    return img.resize((max(1, round(w * factor)), max(1, round(h * factor))), RESAMPLING[method])


def zoom_box(size: tuple[int, int], cx: float, cy: float, factor: float) -> tuple[int, int, int, int]:
    """Boîte de recadrage centrée en (cx, cy) en % ; bornée à l'image."""
    w, h = size
    bw, bh = max(2, round(w / factor)), max(2, round(h / factor))
    x0 = int(np.clip(round(w * cx / 100 - bw / 2), 0, w - bw))
    y0 = int(np.clip(round(h * cy / 100 - bh / 2), 0, h - bh))
    return x0, y0, x0 + bw, y0 + bh


def zoom(
    img: Image.Image, cx: float, cy: float, factor: float, method: str, max_side: int = 2400
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    box = zoom_box(img.size, cx, cy, factor)
    region = to_rgb(img).crop(box)
    scale = min(factor, max_side / max(region.size))
    return upscale(region, scale, method), box


def draw_box(img: Image.Image, box: tuple[int, int, int, int], color: str = "#f47230") -> Image.Image:
    out = to_rgb(img).copy()
    width = max(2, round(max(out.size) / 300))
    ImageDraw.Draw(out).rectangle(box, outline=color, width=width)
    return out


def side_by_side_compare(before: Image.Image, after: Image.Image, position: float = 50) -> Image.Image:
    """Comparateur « rideau » : gauche = avant, droite = après."""
    after = to_rgb(after)
    before = to_rgb(before).resize(after.size, Image.Resampling.LANCZOS) if before.size != after.size else to_rgb(before)
    a, b = np.asarray(before).copy(), np.asarray(after)
    cut = int(a.shape[1] * position / 100)
    a[:, cut:] = b[:, cut:]
    line = max(1, a.shape[1] // 400)
    a[:, max(0, cut - line) : cut + line] = 255
    return Image.fromarray(a)
