import asyncio
import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from api import main

IMAGES = Path(__file__).resolve().parent.parent / "images"
CLASSES = ["paper", "rock", "scissors"]


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def post(client, data, name="hand.png", content_type="image/png"):
    return client.post("/predict", files={"file": (name, data, content_type)})


def encode(img, fmt, **kwargs):
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.parametrize("label", CLASSES)
def test_predicts_sample_of_each_class(client, label):
    r = post(client, (IMAGES / f"{label}.png").read_bytes())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"label", "confidence", "probabilities", "hand_detected", "hand_score"}
    assert body["hand_detected"] is True
    assert body["label"] == label
    assert list(body["probabilities"]) == CLASSES
    assert body["confidence"] == body["probabilities"][label] == max(body["probabilities"].values())
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("fmt,mode", [("JPEG", "RGB"), ("WEBP", "RGB"), ("PNG", "RGBA")])
def test_accepts_other_formats_and_modes(client, fmt, mode):
    data = encode(Image.open(IMAGES / "rock.png").convert(mode), fmt)
    r = post(client, data)
    assert r.status_code == 200
    assert r.json()["label"] == "rock"


def test_phone_photo_is_rotated_by_exif(client):
    # Piksel tersimpan potret, EXIF 6 = tampilkan setelah diputar 90 derajat searah jarum jam.
    stored = Image.open(IMAGES / "scissors.png").rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6
    r = post(client, encode(stored, "PNG", exif=exif))
    expected = post(client, (IMAGES / "scissors.png").read_bytes())
    assert r.json() == expected.json()


def test_content_type_header_is_ignored(client):
    r = post(client, (IMAGES / "paper.png").read_bytes(), "x.txt", "text/plain")
    assert r.status_code == 200


def test_missing_file_field(client):
    assert client.post("/predict").status_code == 422
    assert client.post("/predict", files={"image": b"x"}).status_code == 422


def test_empty_file(client):
    r = post(client, b"")
    assert r.status_code == 400
    assert "empty" in r.json()["detail"]


def test_not_an_image_despite_png_name(client):
    r = post(client, b"this is plain text")
    assert r.status_code == 415
    assert "JPEG, PNG, or WebP" in r.json()["detail"]


def test_unsupported_image_format(client):
    assert post(client, encode(Image.new("RGB", (30, 20)), "GIF")).status_code == 415


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_truncated_image(client, fmt):
    data = encode(Image.open(IMAGES / "rock.png").convert("RGB"), fmt)
    r = post(client, data[: len(data) // 2])
    assert r.status_code == 400
    assert "corrupt" in r.json()["detail"]


@pytest.mark.parametrize("extra", [1, 5 * 1024 * 1024])   # tepat di atas batas, dan jauh di atasnya
def test_file_too_large(client, extra):
    r = post(client, b"\0" * (main.MAX_UPLOAD_BYTES + extra))
    assert r.status_code == 413
    assert f"{main.MAX_UPLOAD_MB} MB" in r.json()["detail"]


def test_file_at_size_limit_passes_size_check(client):
    # PNG sah yang diberi ekor sampai tepat di batas.
    png = (IMAGES / "rock.png").read_bytes()
    assert post(client, png + b"\0" * (main.MAX_UPLOAD_BYTES - len(png))).status_code == 200


@pytest.mark.parametrize("size", [(5001, 5000), (20000, 10000)])   # yang kedua melewati batas Pillow
def test_too_many_pixels(client, size):
    r = post(client, encode(Image.new("1", size), "PNG"))
    assert r.status_code == 413
    assert "megapixels" in r.json()["detail"]


def test_only_one_image_is_decoded_at_a_time(client, monkeypatch):
    active, peak, guard = 0, 0, threading.Lock()
    original = main.decode_image

    def tracked(data):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        try:
            return original(data)
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(main, "decode_image", tracked)
    data = (IMAGES / "rock.png").read_bytes()
    with ThreadPoolExecutor(6) as pool:
        responses = list(pool.map(lambda _: post(client, data), range(6)))
    assert [r.status_code for r in responses] == [200] * 6
    assert peak == 1


def test_endless_upload_is_rejected_after_the_drain_limit(monkeypatch):
    monkeypatch.setattr(main, "DRAIN_SECONDS", 0.1)

    async def endless_receive():
        await asyncio.sleep(0.001)
        return {"type": "http.request", "body": b"x" * 100, "more_body": True}

    async def read_body(scope, receive, send):
        while True:
            await receive()

    async def run():
        limiter = main.LimitBodySize(read_body, max_bytes=1000)
        await asyncio.wait_for(limiter({"type": "http"}, endless_receive, None), timeout=5)

    with pytest.raises(HTTPException) as error:
        asyncio.run(run())
    assert error.value.status_code == 413


def noise():
    return Image.fromarray(np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8))


@pytest.mark.parametrize("img", [
    noise(),
    Image.new("RGB", (300, 200), "white"),
    Image.new("RGB", (300, 200), "black"),
    Image.new("RGB", (300, 200), (20, 130, 50)),     # hijau seperti latar data latih
], ids=["noise", "white", "black", "green"])
def test_image_without_hand_is_rejected(client, img):
    r = post(client, encode(img, "PNG"))
    assert r.status_code == 200
    body = r.json()
    assert body["hand_detected"] is False
    assert 0 <= body["hand_score"] < 1
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=1e-4)
