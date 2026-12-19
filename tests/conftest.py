"""Fixtures partagées."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "data" / "samples"


@pytest.fixture(scope="session")
def samples() -> Path:
    return SAMPLES


@pytest.fixture
def french_csv_bytes() -> bytes:
    content = (
        "id;date;ville;code_postal;prix;actif\n"
        "1;01/02/2025;Évry;01000;1 234,50;oui\n"
        "1;01/02/2025;Paris;01000;1 234,50;oui\n"
        "2;15/03/2025;paris;75001;12,00;non\n"
        "3;20/04/2025;Lyon;69001;;oui\n"
        "3;20/04/2025;Lyon;69001;;oui\n"
    )
    return content.encode("cp1252")


@pytest.fixture
def textured_image() -> Image.Image:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    arr = np.kron(base, np.ones((5, 5), dtype=np.uint8))  # blocs nets 5x5 -> 300x400
    return Image.fromarray(np.stack([arr, np.roll(arr, 3, 1), np.roll(arr, 7, 0)], axis=-1))


def png_bytes(img: Image.Image, **info: str) -> bytes:
    from PIL.PngImagePlugin import PngInfo

    meta = PngInfo()
    for k, v in info.items():
        meta.add_text(k, v)
    buf = io.BytesIO()
    img.save(buf, "PNG", pnginfo=meta)
    return buf.getvalue()
