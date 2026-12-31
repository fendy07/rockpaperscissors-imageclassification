"""Latih model yang dipakai aplikasi: batu, gunting, kertas, dan "bukan tangan", untuk foto di kondisi nyata.

    pip install -r requirements.txt scipy requests
    python train_hand.py prepare     # unduh dan siapkan data (sekitar 1,6 GB) ke data/hand/
    python train_hand.py train       # latih, pilih ambang, lalu TIMPA app/models/rps_mobilenetv2.keras dan config.json
    python train_hand.py evaluate [model.keras ...]

Butuh sekitar 8 GB RAM. Sumber dan lisensi data ada di README bagian "Dataset".
"""

import hashlib
import io
import json
import os
import random
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "hand"
MODELS = ROOT / "app" / "models"
CLASSES = ["paper", "rock", "scissors"]
NO_HAND = 3                                    # indeks keluaran ke-4 model
H, W = 160, 240
SEED = 42

GREEN_URL = "https://github.com/dicodingacademy/assets/releases/download/release/rockpaperscissors.zip"
CGI_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip"
CGI_TEST_URL = "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip"
HAGRID_URL = ("https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/"
              "hagrid-sample-30k-384p.zip")
OPEN_IMAGES = "https://storage.googleapis.com/openimages"

# "rock" di HaGRID adalah tanda tanduk (musik rock), bukan batu, jadi tidak dipakai.
HAGRID_LABELS = {"palm": 0, "stop": 0, "stop_inverted": 0, "fist": 1, "peace": 2, "peace_inverted": 2}
PERSON = {"/m/01g317", "/m/03bt1vf", "/m/04yx4", "/m/05r655", "/m/01bl7v", "/m/0dzct"}
BODY = PERSON | {"/m/02p0tk3", "/m/04hgtk", "/m/031n1", "/m/035r7c", "/m/0k65p", "/m/0dzf4", "/m/03q69",
                 "/m/014sv8", "/m/0283dt1", "/m/0k0pj", "/m/039xj_", "/m/015h_t"}
HAND, ARM = "/m/0k65p", "/m/0dzf4"


# ---------------------------------------------------------------------------
# 1. Menyiapkan data
# ---------------------------------------------------------------------------
def download(url: str, path: Path) -> Path:
    import requests
    if not path.exists():
        print("unduh", url, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as r, open(part, "wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        part.rename(path)
    return path


def unzip(url: str, name: str) -> Path:
    target = DATA / "src" / name
    if not target.exists():
        with zipfile.ZipFile(download(url, DATA / "dl" / f"{name}.zip")) as z:
            z.extractall(target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)
    return target


def fit(img: Image.Image) -> np.ndarray:
    """Orientasi dan ukuran sama dengan preprocess() di app/classifier.py."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.height > img.width:
        img = img.rotate(90, expand=True)
    return np.asarray(img.resize((W, H), Image.BILINEAR), np.uint8)


def split_green(folder: Path) -> dict[str, list[tuple[Path, int]]]:
    """Pembagian 70/15/15 yang sama dengan saat model lama dilatih.

    Model lama dilatih di Windows, yang mengurutkan nama file tanpa membedakan huruf besar
    dan kecil. Urutan itu ditiru di sini supaya data uji lama tetap tidak pernah dilatihkan.
    """
    out = {"train": [], "val": [], "test": []}
    for label, name in enumerate(CLASSES):
        files = sorted((folder / name).glob("*.png"), key=lambda p: p.name.lower())
        random.seed(SEED)
        random.shuffle(files)
        a = int(0.7 * len(files))
        b = a + int(0.15 * len(files))
        for part, chunk in (("train", files[:a]), ("val", files[a:b]), ("test", files[b:])):
            out[part] += [(p, label) for p in chunk]
    return out


def cut_out(path: Path, green: bool) -> np.ndarray:
    """Pisahkan tangan dari latar hijau (rps-cv) atau putih (gambar CGI): RGBA 160x240."""
    from scipy.ndimage import binary_fill_holes
    rgb = np.asarray(Image.open(path).convert("RGB"), np.float32).copy()
    if green:
        other = np.maximum(rgb[..., 0], rgb[..., 2])
        alpha = np.clip((18 - (rgb[..., 1] - other)) / 22, 0, 1)
        rgb[..., 1] = np.minimum(rgb[..., 1], other)          # buang pantulan hijau di tepi tangan
    else:
        dark = 255 - rgb.min(-1)
        alpha = np.maximum(np.clip((dark - 45) / 30, 0, 1), binary_fill_holes(dark > 70))
    mask = Image.fromarray((alpha * 255).astype(np.uint8))
    for f in (ImageFilter.MedianFilter(5), ImageFilter.MinFilter(3), ImageFilter.GaussianBlur(0.6)):
        mask = mask.filter(f)
    img = Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")
    img.putalpha(mask)
    if not green:                                             # 300x300 -> bingkai lanskap 3:2
        frame = Image.new("RGBA", (450, 300))
        frame.paste(img, (75, 0))
        img = frame
    return np.asarray(img.resize((W, H), Image.BILINEAR))


def crop_hand(img, box, scale, rng, jitter=0.25):
    """Potongan berisi tangan; scale = perbandingan sisi potongan terhadap sisi tangan."""
    x, y, w, h = box
    side = max(w, h) * scale
    ratio = rng.choice([1.5, 1 / 1.5, 4 / 3, 0.75, 1.0])
    cw, ch = (side * ratio, side) if ratio > 1 else (side, side / ratio)
    cw, ch = min(cw, img.width), min(ch, img.height)
    cx = x + w / 2 + rng.uniform(-jitter, jitter) * max(cw - w, 0)
    cy = y + h / 2 + rng.uniform(-jitter, jitter) * max(ch - h, 0)
    x0 = min(max(cx - cw / 2, 0), img.width - cw)
    y0 = min(max(cy - ch / 2, 0), img.height - ch)
    return img.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))


def crop_without_hand(img, boxes, rng):
    """Potongan acak dari foto yang sama yang tidak menyentuh kotak tangan mana pun."""
    for _ in range(40):
        cw = rng.uniform(0.3, 1) * img.width
        ch = min(cw * rng.choice([1.5, 1 / 1.5, 0.75]), img.height)
        x, y = rng.uniform(0, img.width - cw), rng.uniform(0, img.height - ch)
        if all(x + cw < b[0] - 4 or b[0] + b[2] + 4 < x or y + ch < b[1] - 4 or b[1] + b[3] + 4 < y for b in boxes):
            return img.crop((int(x), int(y), int(x + cw), int(y + ch)))
    return None


def hagrid_sample(task):
    path, gesture, boxes, labels, part, seed = task
    rng = np.random.default_rng(seed)
    img = Image.open(path).convert("RGB")
    boxes = [(b[0] * img.width, b[1] * img.height, b[2] * img.width, b[3] * img.height) for b in boxes]
    out = {}
    if gesture in HAGRID_LABELS:
        hand = boxes[labels.index(gesture)]
        if part == "test":
            out["close"] = [fit(crop_hand(img, hand, rng.uniform(1.4, 2.2), rng))]
            out["full"] = [fit(img)]
        else:
            ranges = [(1.1, 1.8), (1.5, 3.0), (2.0, 5.0)] if part == "train" else [(1.3, 2.5)]
            out["pos"] = [fit(crop_hand(img, hand, rng.uniform(*r), rng)) for r in ranges]
    empty = crop_without_hand(img, boxes, rng)
    if empty is not None:
        out["neg"] = [fit(empty)]
    return part, HAGRID_LABELS.get(gesture, NO_HAND), out


def prepare_hagrid(folder: Path) -> dict[str, np.ndarray]:
    root = folder / "hagrid-sample-30k-384p"
    tasks, seed = [], 0
    for ann in sorted((root / "ann_train_val").glob("*.json")):
        gesture, info = ann.stem, json.loads(ann.read_text())
        for i, path in enumerate(sorted((root / "hagrid_30k" / f"train_val_{gesture}").glob("*.jpg"))):
            seed += 1
            a = info.get(path.stem)
            if a is None or (gesture in HAGRID_LABELS and gesture not in a["labels"]):
                continue
            if gesture not in HAGRID_LABELS and i % 6:        # isyarat lain: hanya untuk potongan tanpa tangan
                continue
            # Dibagi per ORANG, bukan per foto: orang di data uji tidak pernah dilihat saat pelatihan.
            bucket = int(hashlib.md5(a["user_id"].encode()).hexdigest(), 16) % 100
            part = "test" if bucket < 20 else "val" if bucket < 30 else "train"
            tasks.append((path, gesture, a["bboxes"], a["labels"], part, seed))
    out: dict[str, list] = {}
    with ProcessPoolExecutor() as pool:
        for part, label, images in pool.map(hagrid_sample, tasks, chunksize=32):
            for kind, items in images.items():
                out.setdefault(f"{part}_{kind}", []).extend(items)
                out.setdefault(f"{part}_{kind}_y", []).extend([NO_HAND if kind == "neg" else label] * len(items))
    return {k: np.array(v) for k, v in out.items()}


def prepare_open_images() -> dict[str, np.ndarray]:
    """Foto tanpa manusia, dan foto orang yang diverifikasi manusia tidak memperlihatkan tangan."""
    import pandas as pd
    import requests
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32, max_retries=3))
    out, credits = {}, []
    for part, n_things, n_people in (("validation", 2500, 1200), ("test", 700, 400)):
        def table(url, name, cols):
            return pd.read_csv(download(f"{OPEN_IMAGES}/{url}", DATA / "dl" / name), usecols=cols)
        box = table(f"v5/{part}-annotations-bbox.csv", f"{part}-box.csv", ["ImageID", "LabelName"])
        lab = table(f"v5/{part}-annotations-human-imagelabels-boxable.csv", f"{part}-labels.csv",
                    ["ImageID", "LabelName", "Confidence"])
        meta = table(f"2018_04/{part}/{part}-images-with-rotation.csv", f"{part}-images.csv",
                     ["ImageID", "License", "Author", "OriginalLandingURL"]).set_index("ImageID")
        seen = pd.concat([box, lab[lab.Confidence > 0][["ImageID", "LabelName"]]])
        things = sorted((set(seen.ImageID) & set(meta.index)) - set(seen[seen.LabelName.isin(BODY)].ImageID))
        no_hand = set(lab[(lab.LabelName == HAND) & (lab.Confidence == 0)].ImageID)
        people = sorted((set(box[box.LabelName.isin(PERSON)].ImageID) & no_hand)
                        - set(box[box.LabelName.isin([HAND, ARM])].ImageID))
        for kind, ids, n in (("things", things, n_things), ("people", people, n_people)):
            ids = list(pd.Series(ids).sample(min(n, len(ids)), random_state=SEED))
            credits.append(meta.loc[ids].assign(part=part, kind=kind))

            def get(image_id):
                r = session.get(f"https://s3.amazonaws.com/open-images-dataset/{part}/{image_id}.jpg", timeout=30)
                r.raise_for_status()
                return fit(Image.open(io.BytesIO(r.content)))
            with ThreadPoolExecutor(32) as pool:
                out[f"{part}_{kind}"] = np.stack(list(pool.map(get, ids)))
    pd.concat(credits).to_csv(DATA / "open_images_credits.csv")   # atribusi CC BY 2.0 per foto
    return out


def synthetic(n: int, rng) -> np.ndarray:
    """n derau, n warna polos, n gradien."""
    out = [rng.integers(0, 256, (n, H, W, 3)).astype(np.uint8)]
    a, b = rng.integers(0, 256, (2, n, 1, 1, 3))
    t = np.linspace(0, 1, W)[None, None, :, None]
    out += [np.broadcast_to(a, (n, H, W, 3)).astype(np.uint8),
            np.broadcast_to(a * (1 - t) + b * t, (n, H, W, 3)).astype(np.uint8)]
    return np.concatenate(out)


def plain_background(n: int, rng) -> np.ndarray:
    """Latar polos atau gradien; 40% di antaranya putih sampai abu-abu terang."""
    a = rng.integers(0, 256, (n, 1, 1, 3))
    b = np.where(rng.random((n, 1, 1, 1)) < 0.5, a, rng.integers(0, 256, (n, 1, 1, 3)))
    light, grey = rng.random((n, 1, 1, 1)) < 0.4, rng.integers(170, 256, (n, 1, 1, 1))
    a = np.where(light, grey, a)
    b = np.where(light, grey - rng.integers(0, 40, (n, 1, 1, 1)), b)
    t = np.linspace(0, 1, W)[None, None, :, None]
    return np.broadcast_to(np.clip(a * (1 - t) + b * t, 0, 255), (n, H, W, 3)).astype(np.uint8)


def paste_on(hands: np.ndarray, backgrounds: np.ndarray, rng) -> np.ndarray:
    """Data uji: tangan uji ditempel pada latar uji dengan putaran, ukuran, posisi, dan cahaya acak."""
    out = []
    for hand in hands:
        scale = rng.uniform(0.6, 1.2)
        layer = Image.fromarray(hand).convert("RGBa").rotate(rng.uniform(-60, 60), Image.BILINEAR)
        layer = layer.resize((int(W * scale), int(H * scale)), Image.BILINEAR)
        full = Image.new("RGBa", (W, H))
        full.paste(layer, (int(rng.uniform(0, 1) * (W - layer.width)), int(rng.uniform(0, 1) * (H - layer.height))))
        full = full.convert("RGBA")
        img = Image.fromarray(backgrounds[rng.integers(len(backgrounds))])
        img.paste(full, (0, 0), full)
        light = rng.uniform(0.5, 1.4) * rng.uniform(0.9, 1.1, 3)
        out.append(np.clip(np.asarray(img, np.float32) * light, 0, 255).astype(np.uint8))
    return np.stack(out)


def prepare():
    green = split_green(unzip(GREEN_URL, "green") / "rockpaperscissors" / "rps-cv-images")
    cgi = [(p, k) for k, c in enumerate(CLASSES)
           for p in sorted((unzip(CGI_URL, "cgi") / "rps" / c).glob("*.png"))]
    cgi_test = [(p, k) for k, c in enumerate(CLASSES)
                for p in sorted((unzip(CGI_TEST_URL, "cgi_test") / "rps-test-set" / c).glob("*.png"))]
    train, test = {}, {}
    with ThreadPoolExecutor() as pool:
        for part in ("train", "val"):
            train[f"green_{part}"] = np.stack(list(pool.map(lambda t: fit(Image.open(t[0])), green[part])))
            train[f"cut_{part}"] = np.stack(list(pool.map(lambda t: cut_out(t[0], True), green[part])))
            train[f"green_{part}_y"] = np.array([k for _, k in green[part]])
        held = np.array(["07-" in p.name for p, _ in cgi])        # satu model tangan CGI khusus validasi
        cut = np.stack(list(pool.map(lambda t: cut_out(t[0], False), cgi)))
        y = np.array([k for _, k in cgi])
        train |= {"cgi_train": cut[~held], "cgi_train_y": y[~held], "cgi_val": cut[held], "cgi_val_y": y[held]}
        test["green"] = np.stack(list(pool.map(lambda t: fit(Image.open(t[0])), green["test"])))
        test["green_y"] = np.array([k for _, k in green["test"]])
        test_cut = np.stack(list(pool.map(lambda t: cut_out(t[0], True), green["test"])))
        test["cgi"] = np.stack(list(pool.map(lambda t: fit(Image.open(t[0])), cgi_test)))
        test["cgi_y"] = np.array([k for _, k in cgi_test])
    photos = prepare_open_images()
    train["photos"] = np.concatenate([photos["validation_things"], photos["validation_people"]])
    test["pasted"] = paste_on(test_cut, photos["test_things"], np.random.default_rng(123))
    test["pasted_y"] = test["green_y"]
    hagrid = prepare_hagrid(unzip(HAGRID_URL, "hagrid"))
    for k, v in hagrid.items():
        part, name = k.split("_", 1)
        (test if part == "test" else train)[f"hagrid_{name}" if part == "test" else f"hagrid_{part}_{name}"] = v
    empty = {"things": photos["test_things"], "people": photos["test_people"],
             "synthetic": synthetic(60, np.random.default_rng(2024))}
    for k, v in empty.items():
        test[k], test[f"{k}_y"] = v, np.full(len(v), NO_HAND)
    np.savez(DATA / "train.npz", **train)
    np.savez(DATA / "test.npz", **test)
    print({k: len(v) for k, v in (train | test).items() if not k.endswith("_y")})


# ---------------------------------------------------------------------------
# 2. Pelatihan
# ---------------------------------------------------------------------------
def train():
    import keras
    import tensorflow as tf
    from keras import layers

    keras.utils.set_random_seed(SEED)
    rng = np.random.default_rng(SEED)
    d = dict(np.load(DATA / "train.npz"))
    order = rng.permutation(len(d["photos"]))
    photo_val, photo = d["photos"][order[:400]], d["photos"][order[400:]]
    per_class = [np.flatnonzero(d["hagrid_train_pos_y"] == c) for c in range(3)]

    # Tangan yang sudah dipotong bebas diputar dan diperbesar; foto utuh hanya sedikit.
    move_hand = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.5, fill_mode="constant"),
        layers.RandomZoom((-0.5, 0.8), fill_mode="constant"),
        layers.RandomTranslation(0.2, 0.2, fill_mode="constant")])
    move_background = keras.Sequential([
        layers.RandomFlip(), layers.RandomZoom((-0.5, 0.0), fill_mode="reflect"),
        layers.RandomTranslation(0.2, 0.2, fill_mode="reflect")])
    move_photo = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.1),
        layers.RandomZoom(0.15), layers.RandomTranslation(0.1, 0.1)])

    def lighting(x):
        n = tf.shape(x)[0]
        x = x * tf.random.uniform([n, 1, 1, 3], 0.85, 1.15) * tf.random.uniform([n, 1, 1, 1], 0.55, 1.4)
        mean = tf.reduce_mean(x, [1, 2], keepdims=True)
        return tf.clip_by_value((x - mean) * tf.random.uniform([n, 1, 1, 1], 0.7, 1.3) + mean, 0, 255)

    @tf.function
    def compose(hand, background):
        hand = tf.cast(hand, tf.float32)
        alpha = hand[..., 3:] / 255.0
        moved = move_hand(tf.concat([hand[..., :3] * alpha, alpha * 255], -1), training=True)
        n = tf.shape(hand)[0]
        tint = tf.random.uniform([n, 1, 1, 3], 0.85, 1.15) * tf.random.uniform([n, 1, 1, 1], 0.6, 1.3)
        background = move_background(tf.cast(background, tf.float32), training=True)
        return lighting(tf.clip_by_value(moved[..., :3] * tint, 0, 255) + (1 - moved[..., 3:] / 255.0) * background)

    @tf.function
    def plain_photo(x):
        return move_photo(tf.cast(x, tf.float32), training=True)

    @tf.function
    def lit_photo(x):
        return lighting(move_photo(tf.cast(x, tf.float32), training=True))

    @tf.function
    def empty_photo(x):
        return lighting(move_background(tf.cast(x, tf.float32), training=True))

    def pick(name, n):
        return rng.integers(len(d[name]), size=n)

    def batches():
        while True:
            i, j, k = pick("green_train", 10), pick("cut_train", 10), pick("cgi_train", 8)
            background = photo[rng.integers(len(photo), size=18)]
            flat = np.flatnonzero(rng.random(18) < 0.35)
            background[flat] = plain_background(len(flat), rng)
            c = np.arange(18) % 3                              # HaGRID diambil seimbang antar kelas
            h = np.array([rng.choice(per_class[k]) for k in c])
            x = [plain_photo(d["green_train"][i]),
                 compose(np.concatenate([d["cut_train"][j], d["cgi_train"][k]]), background),
                 lit_photo(d["hagrid_train_pos"][h]),
                 empty_photo(photo[rng.integers(len(photo), size=8)]),
                 empty_photo(d["hagrid_train_neg"][pick("hagrid_train_neg", 7)]),
                 tf.cast(synthetic(1, rng), tf.float32)]
            yield tf.concat(x, 0), np.concatenate(
                [d["green_train_y"][i], d["green_train_y"][j], d["cgi_train_y"][k], c, np.full(18, NO_HAND)])

    data = tf.data.Dataset.from_generator(batches, output_signature=(
        tf.TensorSpec((64, H, W, 3)), tf.TensorSpec((64,), tf.int64))).prefetch(4)

    val = [(d["green_val"], d["green_val_y"]),
           (compose(d["cut_val"], photo_val[rng.integers(400, size=len(d["cut_val"]))]), d["green_val_y"]),
           (compose(d["cgi_val"], plain_background(len(d["cgi_val"]), rng)), d["cgi_val_y"]),
           (d["hagrid_val_pos"][::2], d["hagrid_val_pos_y"][::2]),
           (d["hagrid_val_neg"][::4], d["hagrid_val_neg_y"][::4]),
           (photo_val, np.full(400, NO_HAND)), (synthetic(15, rng), np.full(45, NO_HAND))]
    x_val = np.concatenate([np.asarray(x, np.float32) for x, _ in val])
    y_val = np.concatenate([y for _, y in val])

    base = keras.applications.MobileNetV2(input_shape=(H, W, 3), include_top=False, weights="imagenet")
    inputs = keras.Input((H, W, 3))
    x = base(keras.applications.mobilenet_v2.preprocess_input(inputs), training=False)
    x = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(x))
    model = keras.Model(inputs, layers.Dense(4, activation="softmax")(x), name="rps_hand")
    best = DATA / "best.keras"

    def fit_stage(rate, epochs, steps):
        model.compile(optimizer=keras.optimizers.Adam(rate), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        model.fit(data, steps_per_epoch=steps, epochs=epochs, validation_data=(x_val, y_val),
                  validation_batch_size=64, verbose=2, callbacks=[
                      keras.callbacks.ModelCheckpoint(best, monitor="val_loss", save_best_only=True)])

    base.trainable = False
    fit_stage(1e-3, 2, 60)
    base.trainable = True
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= 54 and not isinstance(layer, layers.BatchNormalization)
    fit_stage(keras.optimizers.schedules.CosineDecay(2e-4, 16 * 80), 16, 80)

    model = keras.models.load_model(best, compile=False)
    threshold = choose_threshold(hand_score(model.predict(x_val, batch_size=64, verbose=0)), y_val)
    results = measure(model, threshold)
    model.save(MODELS / "rps_mobilenetv2.keras")
    save_config(threshold, results)


def hand_score(output: np.ndarray) -> np.ndarray:
    return 1 - output[:, NO_HAND]


def choose_threshold(score: np.ndarray, y: np.ndarray) -> float:
    """Ambang dengan rata-rata tertinggi antara tangan diterima dan bukan tangan ditolak (data validasi)."""
    hand = y != NO_HAND
    grid = np.linspace(0.02, 0.98, 97)
    balance = [np.mean(score[hand] >= t) + np.mean(score[~hand] < t) for t in grid]
    return round(float(np.mean(grid[np.isclose(balance, max(balance))])), 2)


def save_config(threshold: float, results: dict):
    # Akurasi yang ditampilkan di demo: foto nyata dari orang yang tidak ada di data latih.
    real = results["hagrid_close"]
    config = {"class_names": CLASSES, "img_size": [H, W], "test_accuracy": real["accuracy"], "n_test": real["n"],
              "hand_threshold": threshold, "evaluation": results}
    (MODELS / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Pengujian
# ---------------------------------------------------------------------------
def measure(model, threshold: float) -> dict:
    results = {}
    with np.load(DATA / "test.npz") as d:
        for name in ("green", "pasted", "hagrid_close", "hagrid_full", "cgi",
                     "hagrid_neg", "things", "people", "synthetic"):
            y = d[f"{name}_y"]
            out = model.predict(d[name].astype(np.float32), batch_size=64, verbose=0)
            four = out.shape[1] == 4
            accepted = hand_score(out) >= threshold if four else out.max(1) >= threshold
            if y[0] == NO_HAND:
                r = {"n": len(y), "rejected": round(float(np.mean(~accepted)), 4)}
            else:
                shapes = out[:, :3] / out[:, :3].sum(1, keepdims=True)
                right = shapes.argmax(1) == y
                r = {"n": len(y), "accuracy": round(float(np.mean(right)), 4),
                     "accepted": round(float(np.mean(accepted)), 4),
                     "accepted_and_right": round(float(np.mean(accepted & right)), 4)}
                if name == "green":
                    r["loss"] = round(float(-np.mean(np.log(shapes[np.arange(len(y)), y] + 1e-7))), 4)
            results[name] = r
            print(f"{name:13s}", r, flush=True)
    return results


def evaluate(paths: list[str]):
    import keras
    threshold = json.loads((MODELS / "config.json").read_text(encoding="utf-8")).get("hand_threshold", 0.0)
    for path in paths or [str(MODELS / "rps_mobilenetv2.keras")]:
        print(f"\n{path} (ambang {threshold})")
        measure(keras.models.load_model(path, compile=False), threshold)


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prepare":
        prepare()
    elif command == "train":
        train()
    elif command == "evaluate":
        evaluate(sys.argv[2:])
    else:
        sys.exit(__doc__)
