"""API klasifikasi Batu-Gunting-Kertas.

Jalankan dari akar repo: uvicorn api.main:app
atau langsung:           python api/main.py
"""

import asyncio
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

# "python api/main.py" hanya mencari modul di folder api/, jadi akar repo ditambahkan.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.classifier import Classifier, Result

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", 10))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MULTIPART_OVERHEAD = 64 * 1024             # header dan boundary multipart di luar isi file
DRAIN_SECONDS = 30                         # batas waktu membuang sisa unggahan yang ditolak
MAX_PIXELS = 25_000_000                    # file kecil pun bisa mengembang jadi gambar raksasa
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")

TOO_LARGE = f"File is too large. The maximum size is {MAX_UPLOAD_MB} MB."


class LimitBodySize:
    """Tolak body yang terlalu besar tanpa menyimpannya ke memori atau disk.

    Parser multipart menyimpan seluruh body sebelum endpoint dipanggil, jadi batas ukuran
    harus ditegakkan di sini. Sisa body tetap dibaca lalu dibuang, supaya klien menerima
    jawaban 413 dan bukan koneksi yang terputus, tetapi paling lama DRAIN_SECONDS.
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
                try:
                    async with asyncio.timeout(DRAIN_SECONDS):
                        while message.get("more_body", False):
                            message = await receive()
                except TimeoutError:
                    pass
                raise HTTPException(413, TOO_LARGE)
            return message

        await self.app(scope, limited_receive, send)


class Health(BaseModel):
    status: str


class Prediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    # False: gambar tidak tampak berisi tangan, jadi label sebaiknya tidak ditampilkan.
    hand_detected: bool
    hand_score: float


class Error(BaseModel):
    detail: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Server baru menerima koneksi setelah model termuat, dan gagal start bila model rusak.
    app.state.classifier = Classifier()
    yield


app = FastAPI(title="Rock Paper Scissors API", version="1.0.0", lifespan=lifespan)
# Foto 25 megapiksel memakan ratusan MB saat diproses, jadi gambar diproses satu per satu.
# Satu thread khusus, bukan lock: malloc menyimpan memori bekas per thread, sehingga
# banyak thread yang bergantian tetap menumpuk memori sampai beberapa GB.
image_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image")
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
async def predict(request: Request, file: UploadFile = File(description="JPEG, PNG, or WebP photo of a hand")) -> Prediction:
    if file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(413, TOO_LARGE)

    def classify() -> Result:
        return request.app.state.classifier.classify(decode_image(file.file.read()))

    result = await asyncio.get_running_loop().run_in_executor(image_worker, classify)
    probabilities = result.probabilities
    label = max(probabilities, key=probabilities.get)
    return Prediction(
        label=label,
        confidence=probabilities[label],
        probabilities=probabilities,
        hand_detected=result.hand_detected,
        hand_score=result.hand_score,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
