"""Métadonnées d'image : fichier, technique, EXIF, GPS, XMP, couleurs dominantes."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
import pandas as pd
from PIL import ExifTags, Image

from src.core.image.io import LoadedImage, to_rgb
from src.core.utils import human_bytes

_EXIF_IFD = 0x8769
_GPS_IFD = 0x8825
_XMP_RE = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.DOTALL)


@dataclass(slots=True)
class ImageMetadata:
    basic: dict[str, object]
    exif: dict[str, str] = field(default_factory=dict)
    gps: dict[str, float] | None = None
    text_chunks: dict[str, str] = field(default_factory=dict)
    xmp: str | None = None


def _to_float(v: object) -> float:
    if isinstance(v, tuple) and len(v) == 2:
        return v[0] / v[1] if v[1] else 0.0
    try:
        return float(v)  # IFDRational, int, float
    except (TypeError, ValueError):
        return float(Fraction(str(v)))


def _dms_to_decimal(dms: tuple, ref: str) -> float:
    deg, minutes, seconds = (_to_float(x) for x in dms)
    value = deg + minutes / 60 + seconds / 3600
    return -value if ref in ("S", "W") else value


def _readable(value: object) -> str:
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="strict").strip("\x00 ")
            return text if text.isprintable() else f"<{len(value)} octets>"
        except UnicodeDecodeError:
            return f"<{len(value)} octets>"
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value)
    return text if len(text) < 200 else text[:200] + "…"


def extract_exif(img: Image.Image) -> tuple[dict[str, str], dict[str, float] | None]:
    exif = img.getexif()
    if not exif:
        return {}, None
    out: dict[str, str] = {}
    for tag_id, value in exif.items():
        if tag_id in (_EXIF_IFD, _GPS_IFD):
            continue
        out[ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")] = _readable(value)
    for tag_id, value in exif.get_ifd(_EXIF_IFD).items():
        if tag_id in (0x927C,):  # MakerNote : binaire propriétaire volumineux
            continue
        out[ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")] = _readable(value)
    gps = None
    gps_ifd = exif.get_ifd(_GPS_IFD)
    if gps_ifd:
        named = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
        try:
            gps = {
                "latitude": _dms_to_decimal(named["GPSLatitude"], named.get("GPSLatitudeRef", "N")),
                "longitude": _dms_to_decimal(named["GPSLongitude"], named.get("GPSLongitudeRef", "E")),
            }
            if "GPSAltitude" in named:
                gps["altitude_m"] = _to_float(named["GPSAltitude"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            gps = None
    return out, gps


def extract_xmp(raw: bytes) -> str | None:
    match = _XMP_RE.search(raw)
    return match.group(0).decode("utf-8", errors="replace") if match else None


def compute_metadata(loaded: LoadedImage) -> ImageMetadata:
    img, orig = loaded.image, loaded.original
    w, h = img.size
    dpi = orig.info.get("dpi")
    basic: dict[str, object] = {
        "Nom": loaded.name,
        "Format": loaded.format,
        "Type MIME": Image.MIME.get(loaded.format, "?"),
        "Dimensions (px)": f"{w} × {h}",
        "Mégapixels": round(w * h / 1e6, 2),
        "Ratio": _aspect_ratio(w, h),
        "Mode couleur": orig.mode,
        "Canal alpha": "oui" if "A" in img.getbands() else "non",
        "Taille du fichier": human_bytes(len(loaded.raw)),
        "Bits / pixel (compression)": round(8 * len(loaded.raw) / (w * h), 2),
        "Résolution (DPI)": f"{round(_to_float(dpi[0]))} × {round(_to_float(dpi[1]))}" if dpi else "non renseignée",
        "Profil ICC": "oui" if orig.info.get("icc_profile") else "non",
        "Images (animation)": getattr(orig, "n_frames", 1),
        "SHA-256": hashlib.sha256(loaded.raw).hexdigest(),
    }
    exif, gps = extract_exif(orig)
    text_chunks = {str(k): _readable(v) for k, v in (getattr(orig, "text", None) or {}).items()}
    return ImageMetadata(basic=basic, exif=exif, gps=gps, text_chunks=text_chunks, xmp=extract_xmp(loaded.raw))


def _aspect_ratio(w: int, h: int) -> str:
    f = Fraction(w, h).limit_denominator(20)
    return f"{f.numerator}:{f.denominator} ({w / h:.3f})"


def channel_histograms(img: Image.Image, bins: int = 256) -> pd.DataFrame:
    """Histogrammes R, G, B et luminance (format long, prêt pour Plotly)."""
    rgb = np.asarray(to_rgb(img))
    lum = np.asarray(to_rgb(img).convert("L"))
    frames = []
    for name, channel in (("Rouge", rgb[..., 0]), ("Vert", rgb[..., 1]), ("Bleu", rgb[..., 2]), ("Luminance", lum)):
        counts = np.bincount(channel.ravel(), minlength=256)[:256]
        frames.append(pd.DataFrame({"intensité": np.arange(256), "pixels": counts, "canal": name}))
    return pd.concat(frames, ignore_index=True)


def dominant_colors(img: Image.Image, k: int = 6) -> pd.DataFrame:
    """Couleurs dominantes par quantification (coupe médiane) sur une miniature."""
    small = to_rgb(img).copy()
    small.thumbnail((256, 256))
    q = small.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = q.getpalette()[: 3 * k]
    counts = sorted(q.getcolors(), reverse=True)
    total = sum(c for c, _ in counts)
    rows = []
    for count, idx in counts:
        r, g, b = palette[3 * idx : 3 * idx + 3]
        rows.append({"couleur": f"#{r:02x}{g:02x}{b:02x}", "part_%": round(100 * count / total, 1)})
    return pd.DataFrame(rows)


def basic_pixel_stats(img: Image.Image) -> dict[str, float]:
    arr = np.asarray(to_rgb(img)).astype(np.float32)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return {
        "Luminosité moyenne": round(float(lum.mean()), 1),
        "Contraste (écart-type)": round(float(lum.std()), 1),
        "Pixels sombres (<20) %": round(100 * float((lum < 20).mean()), 2),
        "Pixels saturés (>235) %": round(100 * float((lum > 235).mean()), 2),
    }
