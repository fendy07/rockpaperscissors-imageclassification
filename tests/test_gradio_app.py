"""Demo Gradio harus tetap memberi jawaban yang sama lewat modul bersama."""
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def gradio_app():
    sys.path.append(str(ROOT / "app"))    # seperti saat dijalankan dengan `python app/app.py`
    spec = importlib.util.spec_from_file_location("gradio_app", ROOT / "app" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name,label_id,label_en", [
    ("paper", "Kertas ✋", "Paper ✋"),
    ("rock", "Batu ✊", "Rock ✊"),
    ("scissors", "Gunting ✌️", "Scissors ✌️"),
])
def test_demo_predicts_samples(gradio_app, name, label_id, label_en):
    img = Image.open(ROOT / "images" / f"{name}.png")
    for lang, expected in (("id", label_id), ("en", label_en)):
        result = gradio_app.predict(img, lang)
        assert max(result, key=result.get) == expected


def test_demo_without_image(gradio_app):
    assert gradio_app.predict(None) == {}


def test_demo_says_when_there_is_no_hand(gradio_app):
    blank = Image.new("RGB", (300, 200), "white")
    for lang in ("id", "en"):
        assert gradio_app.predict(blank, lang) == gradio_app.TEXTS[lang]["no_hand"]
