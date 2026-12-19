"""Tests de la partie images."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src.core.exceptions import ImageLoadError
from src.core.image import forensics as fx
from src.core.image.io import encode, load_image
from src.core.image.metadata import compute_metadata, dominant_colors
from src.core.image.quality import auto_enhance, estimate_noise, sharpness_report, zoom, zoom_box
from src.core.image.transforms import Step, apply_pipeline
from tests.conftest import png_bytes


def test_load_rejects_garbage():
    with pytest.raises(ImageLoadError):
        load_image(b"ceci n'est pas une image")


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotation 90°
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    li = load_image(buf.getvalue())
    assert li.image.size == (20, 40)


def test_metadata_and_export_strips_exif(textured_image):
    exif = Image.Exif()
    exif[0x010F] = "Fabricant"
    buf = io.BytesIO()
    textured_image.save(buf, "JPEG", exif=exif)
    li = load_image(buf.getvalue(), "photo.jpg")
    meta = compute_metadata(li)
    assert meta.exif["Make"] == "Fabricant"
    assert len(meta.basic["SHA-256"]) == 64
    assert not Image.open(io.BytesIO(encode(li.image, "JPEG"))).getexif()


def test_pipeline(textured_image):
    out = apply_pipeline(
        textured_image,
        [Step("niveaux_de_gris"), Step("pivoter", {"angle": 90}), Step("redimensionner", {"width": 100})],
    )
    assert out.mode == "L" and out.size == (100, 133)


def test_dominant_colors_sum_to_100(textured_image):
    assert dominant_colors(textured_image, 4)["part_%"].sum() == pytest.approx(100, abs=0.5)


def test_noise_estimator_recovers_known_sigma(samples):
    gray = np.asarray(Image.open(samples / "chat.jpg").convert("L")).astype(np.float64)
    noisy = np.clip(gray + np.random.default_rng(0).normal(0, 10, gray.shape), 0, 255).astype(np.uint8)
    assert 8 < estimate_noise(noisy) < 12.5


def test_sharpness_separates_blur_from_noise(samples):
    sharp = Image.open(samples / "chat.jpg")
    blurred = Image.fromarray(cv2.GaussianBlur(np.asarray(sharp), (0, 0), 2))
    noisy_blur = np.asarray(blurred).astype(np.float64) + np.random.default_rng(0).normal(0, 6, np.asarray(blurred).shape)
    noisy_blur = Image.fromarray(np.clip(noisy_blur, 0, 255).astype(np.uint8))
    assert not sharpness_report(sharp).is_blurry
    assert sharpness_report(blurred).is_blurry
    assert sharpness_report(noisy_blur).is_blurry  # le bruit ne doit pas masquer le flou


def test_auto_enhance_improves_edges_without_adding_noise(samples):
    li = load_image((samples / "chat_flou.jpg").read_bytes())
    res = auto_enhance(li.image)
    assert res.after.tenengrad > res.before.tenengrad * 1.2
    assert res.after.noise_sigma <= res.before.noise_sigma + 0.5


def test_zoom_box_is_clamped():
    assert zoom_box((100, 50), 100, 100, 4) == (75, 38, 100, 50)
    out, box = zoom(Image.new("RGB", (100, 50)), 50, 50, 2, "Bicubique")
    assert out.size == (100, 50) and box == (25, 12, 75, 37)


def test_forensics_detects_stable_diffusion_png(textured_image):
    raw = png_bytes(textured_image, parameters="a cat, Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1")
    li = load_image(raw, "gen.png")
    signals = fx.metadata_signals(li, compute_metadata(li))
    assert fx.verdict(signals)[0] == "ia"


def test_forensics_detects_iptc_ai_source(textured_image):
    xmp = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description '
        'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    raw = png_bytes(textured_image) + xmp.encode()  # XMP brut ajouté (lecture par motif)
    li = load_image(raw, "x.png")
    assert any(s.title.startswith("IPTC") for s in fx.metadata_signals(li, compute_metadata(li)))


def test_copy_move_detected_on_sample_and_not_on_original(samples):
    edited = load_image((samples / "cafe_retouche.jpg").read_bytes()).image
    original = load_image((samples / "cafe.jpg").read_bytes()).image
    assert fx.copy_move_detection(edited).n_clusters >= 1
    assert fx.copy_move_detection(original).n_clusters == 0


def test_verdict_is_cautious_without_signals():
    level, sentence = fx.verdict([])
    assert level == "aucun" and "ne prouve pas" in sentence
