"""
Demo Gradio: Klasifikasi Batu-Gunting-Kertas (Rock Paper Scissors)
Model : MobileNetV2 fine-tuned (dari RPS_CNN_Revisi.ipynb)
Input : foto tangan (upload atau webcam)
Output: label dan probabilitas tiap kelas
Bahasa: antarmuka Indonesia dan Inggris (tab)
"""

import os
import json
import keras
import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "rps_mobilenetv2.keras")
CONFIG_PATH = os.path.join(BASE_DIR, "models", "config.json")
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")

# ---------------------------------------------------------------------------
# 1. Muat model dan konfigurasi
# ---------------------------------------------------------------------------
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

# Urutan kelas HARUS sama dengan class_names saat training: ['paper', 'rock', 'scissors']
CLASS_NAMES = CONFIG["class_names"]
IMG_H, IMG_W = CONFIG["img_size"]          # (160, 240) -> tinggi x lebar

model = keras.models.load_model(MODEL_PATH)

# ---------------------------------------------------------------------------
# 2. Preprocessing: sama persis dengan image_dataset_from_directory saat training
#    - RGB 3 kanal
#    - resize ke 160x240 dengan interpolasi bilinear (default Keras)
#    - nilai piksel tetap 0-255 (normalisasi preprocess_input ada DI DALAM model)
# ---------------------------------------------------------------------------
def preprocess(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img)     # foto HP: putar sesuai orientasi EXIF
    img = img.convert("RGB")               # buang kanal alpha / grayscale -> RGB
    # Gambar latih semuanya lanskap (300x200). Foto potret diputar 90 derajat dulu
    # supaya tidak gepeng saat di-resize ke 160x240. Gambar lanskap tidak diubah.
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    x =tf.convert_to_tensor(np.asarray(img), dtype=tf.float32)
    x = tf.image.resize(x, (IMG_H, IMG_W), method="bilinear")
    return tf.expand_dims(x, axis=0).numpy()   # bentuk (1, 160, 240, 3), nilai 0-255

# ---------------------------------------------------------------------------
# 3. Teks antarmuka (Indonesia dan Inggris)
# ---------------------------------------------------------------------------
ACCURACY = f"{CONFIG['test_accuracy'] * 100:.1f}"
N_TEST = CONFIG["n_test"]

TEXTS = {
    "id": {
        "tab": "Bahasa Indonesia",
        "labels": {"paper": "Kertas ✋", "rock": "Batu ✊", "scissors": "Gunting ✌️"},
        "input": "Foto tangan",
        "output": "Prediksi",
        "title": "✊✋✌️ Klasifikasi Batu-Gunting-Kertas",
        "description": (
            "Unggah foto tangan atau ambil gambar dari webcam, lalu model akan menebak "
            "**batu**, **gunting**, atau **kertas**.\n\n"
            f"Model: MobileNetV2 fine-tuned, akurasi data test {ACCURACY}% ({N_TEST} gambar)."
        ),
        "article": (
            "**Catatan:** dataset latih difoto dengan latar hijau dan pencahayaan seragam, "
            "dengan tangan masuk dari samping bingkai (format lanskap). Foto dengan latar ramai, "
            "pencahayaan berbeda, atau format potret bisa saja salah ditebak.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* oleh Julien de la Bruère-Terreault, "
            "lisensi [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
        ),
    },
    "en": {
        "tab": "English",
        "labels": {"paper": "Paper ✋", "rock": "Rock ✊", "scissors": "Scissors ✌️"},
        "input": "Hand photo",
        "output": "Prediction",
        "title": "✊✋✌️ Rock-Paper-Scissors Classification",
        "description": (
            "Upload a photo of your hand or take one with your webcam, and the model will guess "
            "**rock**, **paper**, or **scissors**.\n\n"
            f"Model: fine-tuned MobileNetV2, test accuracy {ACCURACY}% ({N_TEST} images)."
        ),
        "article": (
            "**Note:** the training images were taken against a green background with uniform "
            "lighting, with the hand entering from the side of the frame (landscape format). "
            "Photos with a busy background, different lighting, or portrait format may be "
            "misclassified.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* by Julien de la Bruère-Terreault, "
            "licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
        ),
    },
}


# ---------------------------------------------------------------------------
# 4. Fungsi prediksi
# ---------------------------------------------------------------------------
def predict(img: Image.Image, lang: str = "id"):
    if img is None:
        return {}
    prob = model.predict(preprocess(img), verbose=0)[0]
    labels = TEXTS[lang]["labels"]
    return {labels[c]: float(p) for c, p in zip(CLASS_NAMES, prob)}


# ---------------------------------------------------------------------------
# 5. Antarmuka Gradio
# ---------------------------------------------------------------------------
examples = []
if os.path.isdir(EXAMPLES_DIR):
    examples = [[os.path.join(EXAMPLES_DIR, f)]
                for f in sorted(os.listdir(EXAMPLES_DIR))
                if f.lower().endswith((".png", ".jpg", ".jpeg"))]


def build_interface(lang: str) -> gr.Interface:
    text = TEXTS[lang]
    return gr.Interface(
        fn=lambda img: predict(img, lang),
        inputs=gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label=text["input"]),
        outputs=gr.Label(num_top_classes=3, label=text["output"]),
        title=text["title"],
        description=text["description"],
        article=text["article"],
        examples=examples or None,
        flagging_mode="never",
        api_name=f"predict_{lang}",
    )


with gr.Blocks(title="Rock Paper Scissors Classifier") as demo:
    for lang in TEXTS:
        with gr.Tab(TEXTS[lang]["tab"]):
            build_interface(lang)   # otomatis tampil di tab ini; .render() lagi membuatnya dobel

if __name__ == "__main__":
    demo.launch()
