"""Teks antarmuka Indonesia dan Inggris. Dasarnya teks demo Gradio di app/app.py."""

TEXTS = {
    "id": {
        "name": "Bahasa Indonesia",
        "labels": {"paper": "Kertas ✋", "rock": "Batu ✊", "scissors": "Gunting ✌️"},
        "title": "Klasifikasi Batu-Gunting-Kertas",
        "description": (
            "Unggah foto tangan atau ambil gambar dari kamera, lalu model akan menebak "
            "**batu**, **gunting**, atau **kertas**."
        ),
        "source": "Sumber foto",
        "upload": "Unggah foto",
        "camera": "Kamera",
        "file_input": "Foto tangan (JPG, PNG, atau WebP, maksimal {max_mb} MB)",
        "camera_input": "Arahkan tangan ke kamera, lalu ambil foto",
        "predicting": "Menebak…",
        "result": "Prediksi",
        "confidence": "Tingkat keyakinan {value}",
        "probabilities": "Probabilitas tiap kelas",
        "always_picks": (
            "Model selalu memilih salah satu dari tiga kelas, juga bila tidak ada tangan di foto."
        ),
        "framing_hint": "Tebakan lebih sering salah bila tangan kecil atau jauh dari kamera.",
        "no_hand": (
            "Tidak ada tangan yang dikenali. Coba foto lain dengan tangan yang mengisi "
            "sebagian besar bingkai."
        ),
        "retry": "Coba lagi",
        "details": "Rincian teknis",
        "note_title": "Tips agar tebakan lebih tepat",
        "note": (
            "Pastikan tangan mengisi sebagian besar foto.\n\n"
            "Dataset latih difoto dengan latar hijau dan pencahayaan seragam, dengan tangan masuk "
            "dari samping bingkai (format lanskap). Foto dengan latar ramai, pencahayaan berbeda, "
            "atau format potret bisa saja salah ditebak.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* oleh Julien de la Bruère-Terreault, "
            "lisensi [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
        ),
        "errors": {
            "unreachable": "Layanan prediksi tidak dapat dihubungi. Pastikan API berjalan, atau tunggu sebentar bila baru dinyalakan, lalu coba lagi.",
            "timeout": "Layanan prediksi terlalu lama merespons. Coba lagi sebentar lagi.",
            "not_ready": "Layanan prediksi belum siap. Tunggu sebentar, lalu coba lagi.",
            "busy": "Layanan prediksi sedang sibuk. Tunggu sebentar, lalu coba lagi.",
            "too_large": "Foto terlalu besar. Pilih foto di bawah {max_mb} MB atau perkecil resolusinya.",
            "bad_type": "Isi file ini bukan foto JPG, PNG, atau WebP. Pilih foto lain.",
            "rejected": "File ditolak karena fotonya kosong atau rusak. Pilih foto lain.",
            "server_error": "Layanan prediksi mengalami galat. Coba lagi, atau hubungi pengelola aplikasi.",
            "bad_response": "Jawaban layanan prediksi tidak sesuai format. Hubungi pengelola aplikasi.",
        },
    },
    "en": {
        "name": "English",
        "labels": {"paper": "Paper ✋", "rock": "Rock ✊", "scissors": "Scissors ✌️"},
        "title": "Rock-Paper-Scissors Classification",
        "description": (
            "Upload a photo of your hand or take one with your camera, and the model will guess "
            "**rock**, **paper**, or **scissors**."
        ),
        "source": "Photo source",
        "upload": "Upload photo",
        "camera": "Camera",
        "file_input": "Hand photo (JPG, PNG, or WebP, up to {max_mb} MB)",
        "camera_input": "Point the camera at your hand, then take a photo",
        "predicting": "Guessing…",
        "result": "Prediction",
        "confidence": "Confidence {value}",
        "probabilities": "Probability per class",
        "always_picks": (
            "The model always picks one of the three classes, even if the photo shows no hand."
        ),
        "framing_hint": "Guesses are wrong more often when the hand is small or far from the camera.",
        "no_hand": (
            "No hand was recognized. Try another photo where the hand fills most of the frame."
        ),
        "retry": "Try again",
        "details": "Technical details",
        "note_title": "Tips for a better guess",
        "note": (
            "Make sure the hand fills most of the photo.\n\n"
            "The training images were taken against a green background with uniform lighting, with "
            "the hand entering from the side of the frame (landscape format). Photos with a busy "
            "background, different lighting, or portrait format may be misclassified.\n\n"
            "Dataset: *Rock-Paper-Scissors Images* by Julien de la Bruère-Terreault, "
            "licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)."
        ),
        "errors": {
            "unreachable": "The prediction service can't be reached. Check that the API is running, or wait a moment if it was just started, then try again.",
            "timeout": "The prediction service took too long to respond. Try again in a moment.",
            "not_ready": "The prediction service isn't ready yet. Wait a moment, then try again.",
            "busy": "The prediction service is busy. Wait a moment, then try again.",
            "too_large": "The photo is too large. Choose one under {max_mb} MB or reduce its resolution.",
            "bad_type": "This file isn't a JPG, PNG, or WebP photo. Choose another photo.",
            "rejected": "The file was rejected because the photo is empty or damaged. Choose another photo.",
            "server_error": "The prediction service ran into an error. Try again, or contact the app's administrator.",
            "bad_response": "The prediction service sent an unexpected answer. Contact the app's administrator.",
        },
    },
}


def format_percent(value: float, lang: str) -> str:
    text = f"{value * 100:.1f}%"
    return text.replace(".", ",") if lang == "id" else text
