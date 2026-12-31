"""Latih CNN dari RPS_CNN_Revisi.ipynb dengan data penuh, evaluasi, lalu simpan.

Pemakaian:
    python train_cnn.py [--data FOLDER] [--batch-size 32] [--epochs 40]

Hasil:
    app/models/rps_cnn.keras   model (epoch dengan val_loss terendah)
    app/models/rps_cnn.json    urutan kelas, ukuran input, praproses, hasil uji

Jika proses terputus di tengah jalan, jalankan perintah yang sama lagi: training
dilanjutkan dari epoch terakhir yang selesai. Pakai --fresh untuk mulai dari awal.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

ROOT = Path(__file__).resolve().parent
SEED = 42
CLASSES = ["paper", "rock", "scissors"]
IMG_SIZE = (160, 240)            # tinggi, lebar
RATIO = (0.70, 0.15)             # train, val; sisanya test


def split_files(source):
    """Bagi file 70/15/15 per kelas.

    Hasilnya sama dengan splitfolders (seed 42) di Windows, yaitu pembagian yang
    dipakai semua model di repo ini. splitfolders sendiri tidak dipakai karena
    urutan sort-nya berbeda di Windows dan Linux, sehingga isi data ujinya ikut
    berbeda walaupun seed-nya sama.
    """
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(CLASSES):
        files = sorted((Path(source) / name).glob("[!.]*.png"), key=lambda p: p.name.lower())
        if not files:
            raise SystemExit(f"Tidak ada gambar PNG di {Path(source) / name}")
        random.Random(SEED).shuffle(files)
        a = int(RATIO[0] * len(files))
        b = a + int(RATIO[1] * len(files))
        for split, part in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
            splits[split] += [(str(p), label) for p in part]
    return splits


def load_image(path, label):
    """Sama dengan image_dataset_from_directory: RGB, bilinear, piksel 0-255."""
    img = tf.io.decode_png(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img.set_shape(IMG_SIZE + (3,))
    return img, tf.one_hot(label, len(CLASSES))


def make_dataset(items, batch_size, training=False):
    paths, labels = zip(*items)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(items), seed=SEED)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_cnn():
    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.15, seed=SEED),
        layers.RandomTranslation(0.1, 0.1, seed=SEED),
        layers.RandomContrast(0.2, seed=SEED),
    ], name="augmentasi")(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 128):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inputs, outputs, name="cnn_revisi")


def best_val_loss(log_path):
    if not log_path.exists():
        return None
    with open(log_path, newline="") as f:
        losses = [float(r["val_loss"]) for r in csv.DictReader(f) if r.get("val_loss")]
    return min(losses, default=None)


def evaluate(model, items, batch_size):
    y_true = np.array([label for _, label in items])
    prob = model.predict(make_dataset(items, batch_size), verbose=0)
    y_pred = prob.argmax(axis=1)
    n = len(CLASSES)
    cm = np.bincount(y_true * n + y_pred, minlength=n * n).reshape(n, n)
    loss = -np.log(np.clip(prob[np.arange(len(y_true)), y_true], 1e-7, 1.0)).mean()
    return float((y_pred == y_true).mean()), float(loss), cm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=ROOT / "data" / "rockpaperscissors" / "rps-cv-images", type=Path)
    ap.add_argument("--out", default=ROOT / "app" / "models", type=Path)
    ap.add_argument("--work", default=ROOT / "data" / "cnn_run", type=Path, help="checkpoint dan log training")
    ap.add_argument("--batch-size", type=int, default=32, help="kecilkan (mis. 16) bila RAM terbatas")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--fresh", action="store_true", help="abaikan run sebelumnya, mulai dari awal")
    args = ap.parse_args()

    if args.fresh:
        shutil.rmtree(args.work, ignore_errors=True)
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    best_path, log_path = args.work / "best.keras", args.work / "log.csv"

    keras.utils.set_random_seed(SEED)
    splits = split_files(args.data)
    print({k: len(v) for k, v in splits.items()}, flush=True)

    model = build_cnn()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    previous_best = best_val_loss(log_path) if best_path.exists() else None
    model.fit(
        make_dataset(splits["train"], args.batch_size, training=True),
        validation_data=make_dataset(splits["val"], args.batch_size),
        epochs=args.epochs, verbose=2,
        callbacks=[
            # Setelah dilanjutkan, jangan timpa checkpoint terbaik dengan yang lebih buruk
            keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", mode="min", save_best_only=True,
                                            initial_value_threshold=previous_best),
            keras.callbacks.CSVLogger(log_path, append=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-6, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, verbose=1),
            keras.callbacks.BackupAndRestore(args.work / "backup"),
        ])

    # Bobot terbaik dipilih lewat data validasi; data uji baru disentuh di sini.
    model = keras.models.load_model(best_path, compile=False)
    model_path = args.out / "rps_cnn.keras"
    model.save(model_path)                        # tanpa state optimizer: file lebih kecil
    model = keras.models.load_model(model_path, compile=False)
    val_acc, val_loss, _ = evaluate(model, splits["val"], args.batch_size)
    acc, loss, cm = evaluate(model, splits["test"], args.batch_size)
    if not math.isfinite(loss):
        raise SystemExit("Loss data uji tidak valid")

    test_names = "\n".join(sorted(Path(p).name for p, _ in splits["test"]))
    config = {
        "class_names": CLASSES,
        "img_size": list(IMG_SIZE),
        "preprocessing": {
            "color": "RGB",
            "resize": "bilinear ke img_size (tinggi, lebar)",
            "pixel_range": [0, 255],
            "note": "Normalisasi 1/255 sudah ada di dalam model; jangan dibagi 255 lagi.",
        },
        "test_accuracy": round(acc, 4),
        "test_loss": round(loss, 4),
        "n_test": len(splits["test"]),
        "val_accuracy": round(val_acc, 4),
        "val_loss": round(val_loss, 4),
        "confusion_matrix": cm.tolist(),          # baris = label asli, kolom = prediksi
        "test_split_sha256": hashlib.sha256(test_names.encode()).hexdigest(),
        "versions": {"keras": keras.__version__, "tensorflow": tf.__version__},
    }
    (args.out / "rps_cnn.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
