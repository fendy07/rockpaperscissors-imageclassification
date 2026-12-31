# Rock-Paper-Scissors Image Classification

Classifies a photo of a hand as **rock**, **paper**, or **scissors** using a fine-tuned MobileNetV2, with a Gradio web demo in Indonesian and English.

This started as my final project submission at Dicoding Indonesia (a CNN built from scratch) and was later revised with a cleaner data split, transfer learning, and a demo app.

**Author:** Fendy Hendriyanto

| Rock | Paper | Scissors |
| :---: | :---: | :---: |
| ![Rock](images/rock.png) | ![Paper](images/paper.png) | ![Scissors](images/scissors.png) |

## Results

MobileNetV2, trained with `train.py` and evaluated on test images that were not used for training or model selection:

| Metric | Value |
| --- | --- |
| Test accuracy | 99.4% |
| Test loss | 0.0174 |
| Test images | 331 |

The dataset was photographed against a plain green background with uniform lighting, so this accuracy does not carry over to arbitrary photos. See [Limitations](#limitations).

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
{"label": "rock", "confidence": 0.9999, "probabilities": {"paper": 0.0, "rock": 0.9999, "scissors": 0.0001}}
```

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

## Streamlit UI

The Streamlit app in `ui/` lets you upload a photo or take one with your camera, in Indonesian or English. It does not load the model itself; it sends the photo to a prediction API.

![Streamlit UI showing a scissors prediction](images/ui/unggah-en.png)

```bash
pip install -r ui/requirements.txt
streamlit run ui/streamlit_app.py       # http://localhost:8501
```

| Variable | Default | Description |
| --- | --- | --- |
| `API_URL` | `http://localhost:8000` | Base URL of the API, which must provide `GET /health` and `POST /predict` |
| `API_TIMEOUT` | `30` | Seconds to wait for a prediction |

Browsers only allow camera access on `localhost` or over HTTPS.

To try the UI without the API, start the stand-in with `python tests/fake_api.py`. It always answers "scissors". To run the UI tests: `pip install pytest`, then `pytest tests/test_ui.py`.

## Docker

Run the API and the Streamlit UI together with one command:

```bash
docker compose up --build
```

| Service | Address |
| --- | --- |
| Streamlit UI | <http://localhost:8501> |
| API documentation | <http://localhost:8000/docs> |

The first build downloads TensorFlow and takes a few minutes. The UI starts once the API's health check passes. Stop everything with `docker compose down`. Both ports are only reachable from your own machine, because neither service has authentication.

To change the defaults, create a file named `.env` next to `compose.yaml`. This works the same on Windows, Linux, and macOS:

```
UI_PORT=9501
UI_BIND=0.0.0.0
```

Then run `docker compose up` again. Available variables:

| Variable | Default | Description |
| --- | --- | --- |
| `API_PORT` | `8000` | API port on your machine |
| `UI_PORT` | `8501` | UI port on your machine |
| `UI_BIND` | `127.0.0.1` | Set to `0.0.0.0` to open the UI to other devices on your network |
| `API_URL` | `http://api:8000` | API address as seen from inside the UI container |
| `API_TIMEOUT` | `30` | Seconds the UI waits for a prediction |

The upload limit stays at 10 MB under Compose, because the UI has the same limit built in (`MAX_FILE_MB` in `ui/streamlit_app.py`).

With the services running, `./scripts/smoke_test.sh` checks both of them and the predictions for the three sample images (on Windows, run it from Git Bash).

To run only the Gradio demo:

```bash
docker build -t rps-demo .
docker run --rm -p 7860:7860 rps-demo
```

Then open <http://localhost:7860>.

The images do not include the dataset or the training script. The pinned versions target x86_64. On ARM machines such as Apple Silicon, set `DOCKER_DEFAULT_PLATFORM=linux/amd64` before these commands.

## Dataset

[Rock-Paper-Scissors Images](https://github.com/DrGFreeman/rps-cv) by Julien de la Bruère-Terreault, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is also available on [Kaggle](https://www.kaggle.com/drgfreeman/rockpaperscissors).

2,188 PNG images of 300×200 pixels:

| Class | Images |
| --- | --- |
| paper | 712 |
| rock | 726 |
| scissors | 750 |

The dataset is not stored in this repository. To train the model yourself:

1. Download [rockpaperscissors.zip](https://github.com/dicodingacademy/assets/releases/download/release/rockpaperscissors.zip) and save it as `data/rockpaperscissors.zip`.
2. Extract it:

   ```bash
   python -m zipfile -e data/rockpaperscissors.zip data
   ```

The images should now be in `data/rockpaperscissors/rps-cv-images/`.

## Training

```bash
python train.py
```

The script:

1. Splits the data 70/15/15 into train, validation, and test sets (1,531 / 326 / 331 images, seed 42).
2. Trains a new classification head on a frozen, ImageNet-pretrained MobileNetV2.
3. Fine-tunes the top 30 layers with a low learning rate.
4. Evaluates on the test set and saves `rps_mobilenetv2.keras` and `config.json` to `app/models/`.

Running it **overwrites** the model used by the demo and recreates `data/rps_split/`. Do not run two copies at the same time. The ImageNet weights are downloaded on first use.

Both arguments are optional:

```bash
python train.py <dataset_folder> <output_folder>
```

The model is written to `<output_folder>/models/`. Each training stage runs for up to 8 epochs; change this with the `EPOCHS_TL_HEAD` and `EPOCHS_TL_FINE` environment variables.

### CNN from scratch

`train_cnn.py` trains the CNN from `RPS_CNN_Revisi.ipynb` (584,675 parameters, no pretrained weights) on the full training set:

```bash
python train_cnn.py                    # add --batch-size 16 if RAM is limited
```

It saves `app/models/rps_cnn.keras` and `app/models/rps_cnn.json` (class order, input size, preprocessing, and test results). If the run is interrupted, run the same command again to continue from the last finished epoch; use `--fresh` to start over.

The included model stopped early at epoch 31 (best: epoch 25), taking 46 minutes and about 4 GB of RAM on a 4-core CPU. Result on the 331 test images: accuracy 100%, loss 0.0128.

| Actual \ Predicted | paper | rock | scissors |
| --- | --- | --- | --- |
| paper | 108 | 0 | 0 |
| rock | 0 | 110 | 0 |
| scissors | 0 | 0 | 113 |

The [limitations](#limitations) below apply to this model too. The split matches the one `train.py` produces on Windows. On Linux, `train.py` puts different images in each set even with the same seed, so do not evaluate the included models on a split made there.

## Model

- **Input:** 160×240 RGB, matching the 2:3 aspect ratio of the source images.
- **Augmentation** (training only): flip, rotation, zoom, translation, and contrast.
- **Architecture:** MobileNetV2 → global average pooling → dropout (0.3) → 3-class softmax.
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
├── ui/                     # Streamlit UI, calls the prediction API
├── notebook/               # experiments
├── scripts/                # smoke test for the Compose services
├── tests/
├── compose.yaml            # runs the API and the UI together
├── Dockerfile              # images for the API, UI, and Gradio demo
├── requirements.txt
├── train.py                # trains and exports the demo model
└── train_cnn.py            # trains the CNN from scratch
```

## Limitations

- All training images have a green background, uniform lighting, and a hand entering from the side in landscape orientation.
- Photos with a busy background, different lighting, or a different framing may be misclassified.
- The model always picks one of the three classes, even if the photo shows no hand at all.
