"""Chargement sécurisé et conversions d'images (Pillow <-> NumPy/OpenCV)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import MAX_IMAGE_PIXELS
from src.core.exceptions import ImageLoadError

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"}


@dataclass(frozen=True, slots=True)
class LoadedImage:
    raw: bytes
    name: str
    original: Image.Image  # tel que stocké (pour les métadonnées)
    image: Image.Image  # orienté selon l'EXIF, en RGB ou RGBA (pour l'analyse)

    @property
    def format(self) -> str:
        return self.original.format or "?"


def load_image(raw: bytes, name: str = "image") -> LoadedImage:
    if not raw:
        raise ImageLoadError("Fichier vide.")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()  # détecte les fichiers tronqués / corrompus
        original = Image.open(io.BytesIO(raw))
        original.load()
    except Image.DecompressionBombError as exc:
        raise ImageLoadError("Image trop grande (protection anti « decompression bomb »).") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageLoadError(f"Image illisible ou corrompue : {exc}") from exc
    if original.format not in ALLOWED_FORMATS:
        raise ImageLoadError(f"Format non pris en charge : {original.format}.")

    oriented = ImageOps.exif_transpose(original.copy()) or original.copy()
    if oriented.mode not in ("RGB", "RGBA"):
        oriented = oriented.convert("RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB")
    return LoadedImage(raw=raw, name=name, original=original, image=oriented)


def to_rgb(img: Image.Image, background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA"):
        canvas = Image.new("RGB", img.size, background)
        canvas.paste(img, mask=img.getchannel("A"))
        return canvas
    return img.convert("RGB")


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    return np.asarray(to_rgb(img))[:, :, ::-1].copy()


def bgr_to_pil(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(np.ascontiguousarray(arr[:, :, ::-1]))


def pil_to_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(to_rgb(img).convert("L"))


def thumbnail(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return out


def encode(img: Image.Image, fmt: str = "PNG", quality: int = 92) -> bytes:
    """Encode SANS métadonnées (pas de fuite EXIF/GPS dans les exports)."""
    buf = io.BytesIO()
    fmt = fmt.upper()
    if fmt == "JPEG":
        to_rgb(img).save(buf, "JPEG", quality=quality, optimize=False)
    else:
        img.save(buf, fmt)
    return buf.getvalue()
