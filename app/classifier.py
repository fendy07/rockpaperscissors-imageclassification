"""Pemuatan model, praproses, dan prediksi. Dipakai bersama oleh demo Gradio dan API."""

import json
import threading
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODELS_DIR / "rps_mobilenetv2.keras"
CONFIG_PATH = MODELS_DIR / "config.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def preprocess(img: Image.Image, img_size: tuple[int, int]) -> np.ndarray:
    """Ubah gambar menjadi batch (1, tinggi, lebar, 3) dengan nilai piksel 0-255.

    Sama persis dengan image_dataset_from_directory saat training: RGB dan resize
    bilinear (default Keras). Normalisasi preprocess_input ada DI DALAM model.
    """
    img = ImageOps.exif_transpose(img)     # foto HP: putar sesuai orientasi EXIF
    img = img.convert("RGB")               # buang kanal alpha / grayscale -> RGB
    # Gambar latih semuanya lanskap (300x200). Foto potret diputar 90 derajat dulu
    # supaya tidak gepeng saat di-resize ke 160x240. Gambar lanskap tidak diubah.
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    x = tf.convert_to_tensor(np.asarray(img), dtype=tf.float32)
    x = tf.image.resize(x, img_size, method="bilinear")
    return tf.expand_dims(x, axis=0).numpy()


class Classifier:
    def __init__(self):
        config = load_config()
        # Urutan kelas HARUS sama dengan class_names saat training: ['paper', 'rock', 'scissors']
        self.class_names: list[str] = config["class_names"]
        self.img_size: tuple[int, int] = tuple(config["img_size"])   # (160, 240) -> tinggi x lebar
        self._model = keras.models.load_model(MODEL_PATH)
        # Satu prediksi pada satu waktu: model.predict tidak dijamin aman antar-thread,
        # dan foto besar memakan ratusan MB saat diubah ke float32.
        self._lock = threading.Lock()

    def predict(self, img: Image.Image) -> dict[str, float]:
        """Probabilitas tiap kelas, urut sesuai class_names."""
        with self._lock:
            prob = self._model.predict(preprocess(img, self.img_size), verbose=0)[0]
        return {c: float(p) for c, p in zip(self.class_names, prob)}
