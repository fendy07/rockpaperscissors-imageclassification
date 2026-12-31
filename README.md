# Rock-Paper-Scissors Image Classification

Classifies a photo of a hand as **rock**, **paper**, or **scissors** using a fine-tuned MobileNetV2, and rejects photos that show no hand. It includes a Gradio web demo in Indonesian and English.

This started as my final project submission at Dicoding Indonesia (a CNN built from scratch) and was later revised with a cleaner data split, transfer learning, and a demo app.

**Author:** Fendy Hendriyanto

| Rock | Paper | Scissors |
| :---: | :---: | :---: |
| ![Rock](images/rock.png) | ![Paper](images/paper.png) | ![Scissors](images/scissors.png) |

## Results

MobileNetV2, trained with `train_hand.py`. None of these images were used for training, picking the checkpoint, or setting the threshold, and HaGRID is split by person. "Before" is the previous three-class model, trained only on green-background photos.

**Hand photos: is the shape right?**

| Test set | Images | Before | Now | Now: accepted as a hand and right |
| --- | --- | --- | --- | --- |
| Original dataset, green background | 331 | 99.4% | 100.0% | 100.0% |
| The same hands pasted on varied photos, varied light | 331 | 50.2% | 99.4% | 98.2% |
| HaGRID, real photos cropped close to the hand | 2,166 | 30.7% | 98.7% | 97.2% |
| HaGRID, full frame, small distant hand | 2,166 | 17.6% | 70.5% | 65.2% |
| Computer-generated hands on white | 372 | 52.4% | 99.7% | 98.4% |

**Photos without a hand: are they rejected?** The previous model always answered with a class. The "Before" column shows what an 80% confidence threshold would have rejected.

| Test set | Images | Before, 80% threshold | Now |
| --- | --- | --- | --- |
| Open Images, no people | 700 | 29.6% | 99.4% |
| Open Images, people with no visible hand | 400 | 16.0% | 88.2% |
| HaGRID, crops without the hand | 2,849 | 19.3% | 99.5% |
| Noise, plain colors, gradients | 180 | 1.1% | 100.0% |

Most of the accepted "people" photos show bare feet. The exact numbers are also in `app/models/config.json`.

## Quick start

The trained model is included in the repository, so you can run the demo without the dataset or any training. Python 3.12 is recommended.

```bash
git clone https://github.com/fendy07/rockpaperscissors-imageclassification.git
cd rockpaperscissors-imageclassification

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
python app/app.py
```

Open the address printed in the terminal (by default <http://127.0.0.1:7860>). Loading TensorFlow can take a few minutes the first time.

In the demo you can upload a photo, use your webcam, or paste from the clipboard. Choose the **Bahasa Indonesia** or **English** tab.

## API

A FastAPI service serves the same model over HTTP. Run it from the repository root:

```bash
pip install -r api/requirements.txt
uvicorn api.main:app --port 8000
```

| Endpoint | Description |
| --- | --- |
| `GET /health` | Returns `{"status": "ok"}`. The server only accepts connections once the model is loaded. |
| `POST /predict` | Classifies the image sent in the multipart field `file`. |

```bash
curl -F "file=@images/rock.png" http://127.0.0.1:8000/predict
```

```json
{"label": "rock", "confidence": 0.9999, "probabilities": {"paper": 0.0, "rock": 0.9999, "scissors": 0.0001}, "hand_detected": true, "hand_score": 0.9999}
```

When `hand_detected` is `false`, the photo does not seem to show a hand: ignore `label` and ask for another photo. `hand_score` (0 to 1) is the confidence that a hand is present.

The API accepts JPEG, PNG, and WebP images of up to 10 MB and 25 megapixels. Set the `MAX_UPLOAD_MB` environment variable to change the file size limit. Errors are returned as `{"detail": "..."}`:

| Status | Meaning |
| --- | --- |
| 400 | The file is empty, corrupt, or incomplete |
| 413 | The file or the image dimensions are too large |
| 415 | The file is not a JPEG, PNG, or WebP image |
| 422 | The `file` field is missing |

Interactive documentation is at <http://127.0.0.1:8000/docs>. The API has no authentication or rate limiting, so do not expose it directly to the internet.

## Tests

```bash
pip install -r tests/requirements.txt
pytest
```

## Docker

The image runs the demo only; it does not include the dataset or the training script.

```bash
docker build -t rps-demo .
docker run --rm -p 7860:7860 rps-demo
```

Then open <http://localhost:7860>. The pinned versions target x86_64. On ARM machines such as Apple Silicon, add `--platform linux/amd64` to both commands.

## Dataset

| Source | Used for | License |
| --- | --- | --- |
| [Rock-Paper-Scissors Images](https://github.com/DrGFreeman/rps-cv) by Julien de la Bruère-Terreault (2,188 images) | hands on a green background, also cut out and pasted on other backgrounds | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [HaGRID](https://github.com/hukenovs/hagrid) by Kapitanov et al., through the [30k sample](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) | real hands in real rooms, and crops without a hand | a variant of CC BY-SA 4.0, see the [license](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) |
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) (3,984 photos) | backgrounds and photos without a hand | photos [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); authors are listed in `data/hand/open_images_credits.csv` after `prepare` |
| [rock_paper_scissors](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors) by Laurence Moroney | computer-generated hands of varied skin tones | CC BY 4.0 according to its [Roboflow listing](https://public.roboflow.com/classification/rock-paper-scissors); not confirmed on the author's site |

HaGRID and Rock-Paper-Scissors Images are share-alike: check what that means for the trained model before commercial use. The datasets are not stored in this repository.

## Training

```bash
pip install -r requirements.txt scipy requests
python train_hand.py prepare     # downloads about 1.6 GB into data/hand/
python train_hand.py train       # about 25 minutes on 4 CPU cores, needs about 8 GB of RAM
python train_hand.py evaluate
```

`train` **overwrites** `rps_mobilenetv2.keras` and `config.json` in `app/models/`. It fine-tunes an ImageNet-pretrained MobileNetV2 with a fourth output, "no hand", then picks the acceptance threshold on validation data.

`train.py` is the earlier three-class training on the green-background dataset only. It writes to the same files by default, and a model trained with it never rejects a photo, so give it another output folder:

```bash
python -m zipfile -e data/rockpaperscissors.zip data      # after downloading https://github.com/dicodingacademy/assets/releases/download/release/rockpaperscissors.zip
python train.py data/rockpaperscissors/rps-cv-images data/old-model
```

## Model

- **Input:** 160×240 RGB, matching the 2:3 aspect ratio of the source images.
- **Augmentation** (training only): new backgrounds, flip, rotation, zoom, translation, color, brightness, and contrast.
- **Architecture:** MobileNetV2 → global average pooling → dropout (0.3) → 4-way softmax (paper, rock, scissors, no hand).
- **Preprocessing** is built into the model, so it takes raw pixel values from 0 to 255.

The demo and the API rotate portrait photos by 90° before resizing, so they are not squashed.

## Notebooks

| Notebook | Description |
| --- | --- |
| [RPS_CNN_Revisi.ipynb](notebook/RPS_CNN_Revisi.ipynb) | Revised experiment: an improved CNN compared with MobileNetV2 transfer learning. |
| [DeepLearning_PaperRockScissors_Dicoding.ipynb](notebook/DeepLearning_PaperRockScissors_Dicoding.ipynb) | Original Dicoding submission, kept for reference. |

Both are written in Indonesian. To run them locally, also install Jupyter (`pip install jupyter`). The revised notebook saves its results table to `documents/hasiltest.csv`; its upload cell works only in Google Colab and is skipped elsewhere. The original notebook is written for Colab.

## Project structure

```
├── api/                    # FastAPI service
├── app/
│   ├── app.py              # Gradio demo
│   ├── classifier.py       # model loading, preprocessing, prediction (shared)
│   └── models/             # trained models and config.json
├── images/                 # sample images from the dataset
├── notebook/               # experiments
├── tests/
├── Dockerfile              # container for the demo
├── requirements.txt
├── train_hand.py           # trains the model used by the app
└── train.py                # earlier three-class training
```

## Limitations

- Hold the hand close to the camera. When the hand is small in the frame, the shape is wrong about 3 times in 10.
- Photos of bare feet are often accepted as a hand.
- Other hand gestures, such as a thumbs up, are usually accepted and given the closest of the three classes. Only photos without a hand are rejected.
