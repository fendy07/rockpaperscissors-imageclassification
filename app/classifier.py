"""Pemuatan model, praproses, dan prediksi. Dipakai bersama oleh demo Gradio dan API."""

import json
import threading
from pathlib import Path
from typing import NamedTuple

import keras
import numpy as np
from PIL import Image, ImageOps

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODELS_DIR / "rps_mobilenetv2.keras"
CONFIG_PATH = MODELS_DIR / "config.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def preprocess(img: Image.Image, img_size: tuple[int, int]) -> np.ndarray:
    """Ubah gambar menjadi batch (1, tinggi, lebar, 3) dengan nilai piksel 0-255.

    Harus sama dengan fit() di train_hand.py (diperiksa di tests/test_preprocess.py).
    Resize memakai Pillow karena menghaluskan saat mengecilkan; tf.image.resize hanya
    mengambil sebagian piksel, sehingga foto HP yang besar menjadi kasar.
    Normalisasi preprocess_input ada DI DALAM model.
    """
    img = ImageOps.exif_transpose(img)     # foto HP: putar sesuai orientasi EXIF
    img = img.convert("RGB")               # buang kanal alpha / grayscale -> RGB
    # Gambar latih semuanya lanskap (300x200). Foto potret diputar 90 derajat dulu
    # supaya tidak gepeng saat di-resize ke 160x240. Gambar lanskap tidak diubah.
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    height, width = img_size
    img = img.resize((width, height), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)[None]


class Result(NamedTuple):
    probabilities: dict[str, float]   # tiga kelas, berjumlah 1: "bila ini tangan, bentuk apa?"
    hand_score: float                 # keyakinan 0-1 bahwa ada tangan batu, gunting, atau kertas
    hand_detected: bool               # False: abaikan label, minta foto lain


class Classifier:
    def __init__(self):
        config = load_config()
        # Urutan kelas HARUS sama dengan class_names saat training: ['paper', 'rock', 'scissors']
        self.class_names: list[str] = config["class_names"]
        self.img_size: tuple[int, int] = tuple(config["img_size"])   # (160, 240) -> tinggi x lebar
        # Keluaran ke-4 model adalah "bukan tangan". Config tanpa hand_threshold (hasil train.py,
        # model tiga kelas) tetap jalan, hanya saja tidak pernah menolak gambar.
        self.hand_threshold: float = config.get("hand_threshold", 0.0)
        self._model = keras.models.load_model(MODEL_PATH)
        # Satu prediksi pada satu waktu: model.predict tidak dijamin aman antar-thread.
        self._lock = threading.Lock()

    def classify(self, img: Image.Image) -> Result:
        with self._lock:
            output = self._model.predict(preprocess(img, self.img_size), verbose=0)[0].astype(float)
        shapes = output[: len(self.class_names)]      # urut sesuai class_names
        hand_score = float(np.clip(shapes.sum() / output.sum(), 0, 1))
        shapes = shapes / max(shapes.sum(), 1e-12)
        return Result(
            probabilities={c: float(p) for c, p in zip(self.class_names, shapes)},
            hand_score=hand_score,
            hand_detected=hand_score >= self.hand_threshold,
        )

    def predict(self, img: Image.Image) -> dict[str, float]:
        """Probabilitas tiap kelas, urut sesuai class_names, tanpa memeriksa apakah ada tangan."""
        return self.classify(img).probabilities
