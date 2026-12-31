"""
UI Streamlit: Klasifikasi Batu-Gunting-Kertas (Rock Paper Scissors)
Input : foto tangan (unggah atau kamera)
Output: label, tingkat keyakinan, dan probabilitas tiap kelas dari API prediksi

Jalankan dari akar repositori:
    API_URL=http://localhost:8000 streamlit run ui/streamlit_app.py
"""

import hashlib
import io
import logging

import streamlit as st
from PIL import Image, ImageOps

import api_client
from api_client import ApiError, Prediction
from texts import TEXTS, format_percent

logger = logging.getLogger(__name__)

# Galat yang mungkin hilang bila permintaan yang sama dikirim ulang.
RETRYABLE = {"unreachable", "timeout", "not_ready", "busy", "server_error"}

MAX_FILE_MB = 10    # sama dengan batas bawaan API (MAX_UPLOAD_MB)

# Petunjuk bawaan Streamlit menyebut batas server (config.toml), bukan MAX_FILE_MB.
HIDE_UPLOADER_HINT = (
    "<style>[data-testid='stFileUploaderDropzoneInstructions'] {display: none}</style>"
)


def show_error(error: ApiError, lang: str) -> None:
    text = TEXTS[lang]
    st.error(text["errors"][error.code].format(max_mb=MAX_FILE_MB), icon=":material/error:")
    if error.code in RETRYABLE:
        # Menekan tombol menjalankan ulang skrip; galat tidak disimpan, jadi API dipanggil lagi.
        st.button(text["retry"], key="retry", icon=":material/refresh:")
    if error.detail.startswith("HTTP "):
        # Hanya jawaban API. Galat koneksi memuat alamat internal, jadi cukup di log server.
        with st.expander(text["details"]):
            st.text(error.detail)


def get_prediction(photo) -> Prediction:
    """Panggil API sekali per foto; ganti bahasa tidak mengirim ulang foto yang sama."""
    if photo.size > MAX_FILE_MB * 1024 * 1024:
        raise ApiError("too_large")
    data = photo.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    cached = st.session_state.get("prediction")
    if cached and cached[0] == digest:
        return cached[1]
    result = api_client.predict(data, photo.name, photo.type or "application/octet-stream")
    st.session_state["prediction"] = (digest, result)
    return result


def show_photo(photo) -> None:
    try:
        with Image.open(io.BytesIO(photo.getvalue())) as img:
            st.image(ImageOps.exif_transpose(img).convert("RGB"))
    except Exception:  # API bisa saja menerima gambar yang tidak bisa dibuka di sini
        logger.info("Pratinjau tidak bisa dibuat untuk berkas unggahan")


def show_result(result: Prediction, lang: str) -> None:
    text = TEXTS[lang]
    if result.hand_detected is False:   # label dan probabilitas tidak bermakna
        st.warning(text["no_hand"], icon=":material/front_hand:")
        return
    st.caption(text["result"])
    st.header(text["labels"].get(result.label, result.label), anchor=False)
    st.markdown(text["confidence"].format(value=f"**{format_percent(result.confidence, lang)}**"))
    st.caption(text["probabilities"])
    for name, value in sorted(result.probabilities.items(), key=lambda item: -item[1]):
        st.progress(value, text=f"{text['labels'].get(name, name)}: {format_percent(value, lang)}")
    st.caption(text["framing_hint"] if result.hand_detected else text["always_picks"])


def main() -> None:
    st.set_page_config(page_title="Rock Paper Scissors Classifier", page_icon="✌️")

    lang = st.segmented_control(
        "Bahasa / Language",
        options=list(TEXTS),
        format_func=lambda code: TEXTS[code]["name"],
        default="id",
        required=True,
        key="lang",
        label_visibility="collapsed",
    )
    text = TEXTS[lang]

    st.title(text["title"], anchor=False)
    st.markdown(text["description"])

    source = st.segmented_control(
        text["source"],
        options=["upload", "camera"],
        format_func=lambda name: text[name],
        default="upload",
        required=True,
        key="source",
    )
    # Kamera baru dipasang saat dipilih, supaya izin kamera tidak diminta di awal.
    if source == "camera":
        photo = st.camera_input(text["camera_input"], key="camera")
    else:
        st.html(HIDE_UPLOADER_HINT)
        photo = st.file_uploader(
            text["file_input"].format(max_mb=MAX_FILE_MB),
            type=["jpg", "jpeg", "png", "webp"],
            key="file",
        )

    if photo is None:
        try:
            api_client.check_health()
        except ApiError as error:
            logger.warning("Pemeriksaan API gagal: %s (%s)", error.code, error.detail)
            show_error(error, lang)
    else:
        try:
            with st.spinner(text["predicting"]):
                result = get_prediction(photo)
        except ApiError as error:
            logger.warning("Prediksi gagal: %s (%s)", error.code, error.detail)
            show_error(error, lang)
        else:
            if source == "camera":   # widget kamera sudah menampilkan fotonya
                show_result(result, lang)
            else:
                photo_column, result_column = st.columns(2, gap="medium")
                with photo_column:
                    show_photo(photo)
                with result_column:
                    show_result(result, lang)

    with st.expander(text["note_title"]):
        st.markdown(text["note"])


main()
