"""Transformations d'image composables (patron « registre » + pipeline).

Chaque transformation est une fonction pure `Image -> Image` enregistrée par un
décorateur ; un pipeline est une simple liste d'étapes (nom, paramètres) :
facile à tester, à rejouer et à afficher.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.core.image.io import bgr_to_pil, pil_to_bgr, pil_to_gray, to_rgb

Transform = Callable[..., Image.Image]
REGISTRY: dict[str, Transform] = {}

RESAMPLING = {
    "Plus proche voisin (pixels nets)": Image.Resampling.NEAREST,
    "Bilinéaire": Image.Resampling.BILINEAR,
    "Bicubique": Image.Resampling.BICUBIC,
    "Lanczos (meilleure qualité)": Image.Resampling.LANCZOS,
}


def register(name: str) -> Callable[[Transform], Transform]:
    def decorator(func: Transform) -> Transform:
        REGISTRY[name] = func
        return func

    return decorator


@dataclass(frozen=True, slots=True)
class Step:
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({args})"


def apply_pipeline(img: Image.Image, steps: list[Step]) -> Image.Image:
    out = img
    for step in steps:
        if step.name not in REGISTRY:
            raise KeyError(f"Transformation inconnue : {step.name}")
        out = REGISTRY[step.name](out, **step.params)
    return out


# --------------------------------------------------------------------------- #
# Géométrie
# --------------------------------------------------------------------------- #
@register("recadrer")
def crop(img: Image.Image, left: float = 0, top: float = 0, right: float = 100, bottom: float = 100) -> Image.Image:
    """Recadrage en pourcentages (indépendant de la résolution)."""
    w, h = img.size
    box = (int(w * left / 100), int(h * top / 100), int(w * right / 100), int(h * bottom / 100))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        return img
    return img.crop(box)


@register("redimensionner")
def resize(
    img: Image.Image,
    width: int,
    height: int | None = None,
    keep_ratio: bool = True,
    method: str = "Lanczos (meilleure qualité)",
) -> Image.Image:
    w, h = img.size
    if keep_ratio or not height:
        height = max(1, round(h * width / w))
    return img.resize((int(width), int(height)), RESAMPLING[method])


@register("pivoter")
def rotate(img: Image.Image, angle: float = 0, expand: bool = True) -> Image.Image:
    if angle % 360 == 0:
        return img
    fill: int | tuple[int, ...] = {"RGBA": (255, 255, 255, 0), "L": 255, "LA": (255, 0)}.get(img.mode, (255, 255, 255))
    return img.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=expand, fillcolor=fill)


@register("miroir")
def flip(img: Image.Image, horizontal: bool = False, vertical: bool = False) -> Image.Image:
    if horizontal:
        img = ImageOps.mirror(img)
    if vertical:
        img = ImageOps.flip(img)
    return img


# --------------------------------------------------------------------------- #
# Couleur & tonalité
# --------------------------------------------------------------------------- #
@register("niveaux_de_gris")
def grayscale(img: Image.Image) -> Image.Image:
    return to_rgb(img).convert("L")


@register("ajustements")
def adjust(
    img: Image.Image, brightness: float = 1.0, contrast: float = 1.0, saturation: float = 1.0, sharpness: float = 1.0
) -> Image.Image:
    out = img if img.mode in ("RGB", "L") else to_rgb(img)
    for enhancer, factor in (
        (ImageEnhance.Brightness, brightness),
        (ImageEnhance.Contrast, contrast),
        (ImageEnhance.Color, saturation),
        (ImageEnhance.Sharpness, sharpness),
    ):
        if factor != 1.0 and not (enhancer is ImageEnhance.Color and out.mode == "L"):
            out = enhancer(out).enhance(factor)
    return out


@register("negatif")
def invert(img: Image.Image) -> Image.Image:
    return ImageOps.invert(img if img.mode in ("RGB", "L") else to_rgb(img))


@register("sepia")
def sepia(img: Image.Image) -> Image.Image:
    arr = np.asarray(to_rgb(img)).astype(np.float32)
    kernel = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], dtype=np.float32)
    return Image.fromarray(np.clip(arr @ kernel.T, 0, 255).astype(np.uint8))


@register("egalisation_clahe")
def clahe(img: Image.Image, clip_limit: float = 2.0, tile: int = 8) -> Image.Image:
    """Égalisation adaptative du contraste sur la luminance (couleurs préservées)."""
    op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    if img.mode == "L":
        return Image.fromarray(op.apply(np.asarray(img)))
    lab = cv2.cvtColor(pil_to_bgr(img), cv2.COLOR_BGR2LAB)
    lab[..., 0] = op.apply(lab[..., 0])
    return bgr_to_pil(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))


# --------------------------------------------------------------------------- #
# Filtres
# --------------------------------------------------------------------------- #
@register("flou_gaussien")
def gaussian_blur(img: Image.Image, radius: float = 2.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


@register("contours_canny")
def canny(img: Image.Image, low: int = 80, high: int = 160) -> Image.Image:
    gray = cv2.GaussianBlur(pil_to_gray(img), (3, 3), 0)
    return Image.fromarray(cv2.Canny(gray, low, high))


@register("seuillage_otsu")
def otsu(img: Image.Image) -> Image.Image:
    _, binary = cv2.threshold(pil_to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(binary)


@register("accentuation")
def unsharp(img: Image.Image, radius: float = 2.0, percent: int = 120, threshold: int = 3) -> Image.Image:
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
