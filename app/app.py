"""
Demo Gradio: Klasifikasi Batu-Gunting-Kertas (Rock Paper Scissors)
Model : MobileNetV2 fine-tuned (dari RPS_CNN_Revisi.ipynb)
Input : foto tangan (upload atau webcam)
Output: label dan probabilitas tiap kelas
Bahasa: antarmuka Indonesia dan Inggris (tab)
"""

import os

import gradio as gr
from PIL import Image

from classifier import Classifier, load_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(BASE_DIR, "examples")

# ---------------------------------------------------------------------------
# 1. Muat model dan konfigurasi (praproses dan prediksi ada di classifier.py)
# ---------------------------------------------------------------------------
CONFIG = load_config()
classifier = Classifier()

# ---------------------------------------------------------------------------
# 2. Teks antarmuka (Indonesia dan Inggris)
# ---------------------------------------------------------------------------
ACCURACY = f"{CONFIG['test_accuracy'] * 100:.1f}"
N_TEST = CONFIG["n_test"]

TEXTS = {
    "id": {
        "tab": "Bahasa Indonesia",
        "labels": {"paper": "Kertas ✋", "rock": "Batu ✊", "scissors": "Gunting ✌️"},
        "no_hand": "Tidak ada tangan yang dikenali. Coba foto lain.",
        "input": "Foto tangan",
        "output": "Prediksi",
        "title": "✊✋✌️ Klasifikasi Batu-Gunting-Kertas",
        "description": (
            "Unggah foto tangan atau ambil gambar dari webcam, lalu model akan menebak "
            "**batu**, **gunting**, atau **kertas**.\n\n"
            f"Model: MobileNetV2 fine-tuned, akurasi {ACCURACY}% pada {N_TEST} foto tangan dari dekat "
            "milik orang yang tidak ada di data latih."
        ),
        "article": (
            "**Catatan:** dekatkan tangan ke kamera sampai mengisi sebagian besar foto. Tangan yang "
            "kecil atau jauh sering salah ditebak. Foto tanpa tangan ditolak, tetapi foto kaki dan "
            "isyarat tangan lain masih bisa lolos.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* oleh Julien de la Bruère-Terreault, "
            "lisensi [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), ditambah HaGRID, "
            "Open Images, dan rock_paper_scissors dari Laurence Moroney (rincian di README)."
        ),
    },
    "en": {
        "tab": "English",
        "labels": {"paper": "Paper ✋", "rock": "Rock ✊", "scissors": "Scissors ✌️"},
        "no_hand": "No hand recognized. Try another photo.",
        "input": "Hand photo",
        "output": "Prediction",
        "title": "✊✋✌️ Rock-Paper-Scissors Classification",
        "description": (
            "Upload a photo of your hand or take one with your webcam, and the model will guess "
            "**rock**, **paper**, or **scissors**.\n\n"
            f"Model: fine-tuned MobileNetV2, {ACCURACY}% accurate on {N_TEST} close-up hand photos "
            "of people who are not in the training data."
        ),
        "article": (
            "**Note:** hold your hand close to the camera so it fills most of the photo. Small or "
            "distant hands are often misclassified. Photos without a hand are rejected, but photos of "
            "feet and other hand gestures can still get through.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* by Julien de la Bruère-Terreault, "
            "licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), plus HaGRID, "
            "Open Images, and rock_paper_scissors by Laurence Moroney (details in the README)."
        ),
    },
}


# ---------------------------------------------------------------------------
# 3. Fungsi prediksi
# ---------------------------------------------------------------------------
def predict(img: Image.Image, lang: str = "id"):
    if img is None:
        return {}
    labels = TEXTS[lang]["labels"]
    result = classifier.classify(img)
    if not result.hand_detected:
        return TEXTS[lang]["no_hand"]      # gr.Label menampilkan teks biasa tanpa persentase
    return {labels[c]: p for c, p in result.probabilities.items()}


# ---------------------------------------------------------------------------
# 4. Antarmuka Gradio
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
