"""API klasifikasi Batu-Gunting-Kertas. Jalankan dari akar repo: uvicorn api.main:app"""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.classifier import Classifier

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 10))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024             # header dan boundary multipart di luar isi file
MAX_PIXELS = 25_000_000                    # file kecil pun bisa mengembang jadi gambar raksasa
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")

TOO_LARGE = f"File is too large. The maximum size is {MAX_UPLOAD_MB} MB."


class LimitBodySize:
    """Tolak body yang terlalu besar tanpa menyimpannya ke memori atau disk.

    Parser multipart menyimpan seluruh body sebelum endpoint dipanggil, jadi batas ukuran
    harus ditegakkan di sini. Sisa body tetap dibaca lalu dibuang, supaya klien menerima
    jawaban 413 dan bukan koneksi yang terputus.
    """

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                while message.get("more_body", False):
                    message = await receive()
                raise HTTPException(413, TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


class Health(BaseModel):
    status: str


class Prediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


class Error(BaseModel):
    detail: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Server baru menerima koneksi setelah model termuat, dan gagal start bila model rusak.
    app.state.classifier = Classifier()
    yield


app = FastAPI(title="Rock Paper Scissors API", version="1.0.0", lifespan=lifespan)
app.add_middleware(LimitBodySize, max_bytes=MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD)


def decode_image(data: bytes) -> Image.Image:
    """Baca gambar berdasarkan isinya; nama file dan Content-Type dari klien tidak dipercaya."""
    if not data:
        raise HTTPException(400, "The file is empty.")
    try:
        img = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
    except UnidentifiedImageError:
        raise HTTPException(415, "The file is not a readable JPEG, PNG, or WebP image.")
    except Image.DecompressionBombError:
        raise HTTPException(413, too_many_pixels())
    except Exception:
        raise HTTPException(400, "The image is corrupt or incomplete.")
    if img.width * img.height > MAX_PIXELS:
        raise HTTPException(413, too_many_pixels())
    try:
        img.load()
        img.getexif()
    except Exception:                      # Pillow melempar beragam jenis galat untuk file rusak
        raise HTTPException(400, "The image is corrupt or incomplete.")
    return img


def too_many_pixels() -> str:
    return f"Image dimensions are too large. The maximum is {MAX_PIXELS // 1_000_000} megapixels."


@app.get("/health")
def health() -> Health:
    return Health(status="ok")


@app.post(
    "/predict",
    responses={
        400: {"model": Error, "description": "Empty or corrupt image"},
        413: {"model": Error, "description": "File or image dimensions too large"},
        415: {"model": Error, "description": "Not a JPEG, PNG, or WebP image"},
    },
)
def predict(request: Request, file: UploadFile = File(description="JPEG, PNG, or WebP photo of a hand")) -> Prediction:
    if file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, TOO_LARGE)
    probabilities = request.app.state.classifier.predict(decode_image(file.file.read()))
    label = max(probabilities, key=probabilities.get)
    return Prediction(label=label, confidence=probabilities[label], probabilities=probabilities)
