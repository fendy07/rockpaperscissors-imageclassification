"""Tes UI Streamlit terhadap API tiruan. Jalankan: pytest tests/test_ui.py"""

import io
import socket
import sys
import threading
import time
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "ui"), str(ROOT / "tests")]

import api_client  # noqa: E402
from fake_api import PREDICTION, make_server  # noqa: E402
from texts import TEXTS  # noqa: E402

PHOTO = (ROOT / "images" / "scissors.png").read_bytes()


@pytest.fixture
def api(monkeypatch):
    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("API_URL", f"http://127.0.0.1:{server.server_port}/")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def dead_api(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("API_URL", f"http://127.0.0.1:{port}")


def open_app():
    app = AppTest.from_file(str(ROOT / "ui" / "streamlit_app.py"), default_timeout=20).run()
    assert not app.exception
    return app


def upload(app, data=PHOTO, name="scissors.png", mime="image/png"):
    app.file_uploader(key="file").upload(name, data, mime).run()
    assert not app.exception
    return app


def progress_texts(app):
    return [p.proto.text for p in app.get("progress")]


def errors(app):
    return [e.value for e in app.error]


def test_upload_shows_label_confidence_and_probabilities(api):
    app = upload(open_app())
    assert not app.error
    assert app.header[0].value == "Gunting ✌️"
    assert "Tingkat keyakinan **96,2%**" in [m.value for m in app.markdown]
    assert progress_texts(app) == ["Gunting ✌️: 96,2%", "Kertas ✋: 3,1%", "Batu ✊: 0,7%"]


def test_switching_language_keeps_photo_and_does_not_resend(api):
    app = upload(open_app())
    app.segmented_control(key="lang").set_value("en").run()
    assert app.title[0].value == TEXTS["en"]["title"]
    assert app.header[0].value == "Scissors ✌️"
    assert progress_texts(app)[0] == "Scissors ✌️: 96.2%"
    assert api.uploads == ["scissors.png"]


def test_camera_photo_is_predicted(api):
    app = open_app()
    app.segmented_control(key="source").set_value("camera").run()
    jpeg = io.BytesIO()
    Image.open(io.BytesIO(PHOTO)).save(jpeg, "JPEG")
    app.camera_input(key="camera").set_value(("foto.jpg", jpeg.getvalue(), "image/jpeg")).run()
    assert not app.exception
    assert app.header[0].value == "Gunting ✌️"
    assert len(api.uploads) == 1


def test_api_down_is_reported_before_and_after_upload(dead_api):
    app = open_app()
    assert errors(app) == [TEXTS["id"]["errors"]["unreachable"]]
    upload(app)
    assert errors(app) == [TEXTS["id"]["errors"]["unreachable"]]
    assert not app.header


def test_retry_after_api_recovers(api):
    api.predict = (503, {"detail": "Model is loading"})
    app = upload(open_app())
    assert errors(app) == [TEXTS["id"]["errors"]["not_ready"]]
    api.predict = None
    app.button(key="retry").click().run()
    assert not app.error
    assert app.header[0].value == "Gunting ✌️"


def test_photo_without_hand_shows_no_label_or_percentage(api):
    api.predict = (200, PREDICTION | {"hand_detected": False, "hand_score": 0.04})
    app = upload(open_app())
    assert [w.value for w in app.warning] == [TEXTS["id"]["no_hand"]]
    assert not app.header and not progress_texts(app) and not app.error
    assert not any("%" in m.value for m in app.markdown)


@pytest.mark.parametrize(
    ("extra", "caption"),
    [({}, "always_picks"), ({"hand_detected": True, "hand_score": 0.98}, "framing_hint")],
)
def test_note_below_result_depends_on_hand_check(api, extra, caption):
    api.predict = (200, PREDICTION | extra)
    app = upload(open_app())
    assert app.header[0].value == "Gunting ✌️"
    assert not app.warning
    assert app.caption[-1].value == TEXTS["id"][caption]


def test_non_image_file_is_rejected_without_retry(api):
    app = upload(open_app(), b"bukan gambar", "rusak.png")
    assert errors(app) == [TEXTS["id"]["errors"]["bad_type"]]
    assert not app.button


def test_oversized_file_is_rejected_without_calling_api(api):
    app = upload(open_app(), b"0" * (10 * 1024 * 1024 + 1), "besar.png")
    assert errors(app) == [TEXTS["id"]["errors"]["too_large"].format(max_mb=10)]
    assert api.uploads == []


@pytest.mark.parametrize(
    ("status", "code"),
    [(400, "rejected"), (404, "server_error"), (413, "too_large"), (415, "bad_type"),
     (422, "rejected"), (429, "busy"), (500, "server_error"), (503, "not_ready")],
)
def test_http_status_maps_to_message(api, status, code):
    api.predict = (status, {"detail": "alasan"})
    with pytest.raises(api_client.ApiError) as caught:
        api_client.predict(PHOTO, "a.png", "image/png")
    assert caught.value.code == code
    assert "alasan" in caught.value.detail


@pytest.mark.parametrize(
    "body",
    [[], {"label": "rock"}, {"label": "rock", "confidence": 0.9, "probabilities": {}},
     {"label": "rock", "confidence": 99, "probabilities": {"rock": 99}},
     {"label": "rock", "confidence": 0.9, "probabilities": {"rock": float("nan")}},
     {"label": "rock", "confidence": 0.9, "probabilities": {"rock": 0.9}, "hand_detected": "no"}],
)
def test_malformed_answer_is_reported(api, body):
    api.predict = (200, body)
    with pytest.raises(api_client.ApiError) as caught:
        api_client.predict(PHOTO, "a.png", "image/png")
    assert caught.value.code == "bad_response"


def test_slow_api_times_out(monkeypatch):
    with socket.create_server(("127.0.0.1", 0)) as silent:
        monkeypatch.setenv("API_URL", f"http://127.0.0.1:{silent.getsockname()[1]}")
        monkeypatch.setenv("API_TIMEOUT", "0.3")
        start = time.monotonic()
        with pytest.raises(api_client.ApiError) as caught:
            api_client.predict(PHOTO, "a.png", "image/png")
        assert caught.value.code == "timeout"
        assert time.monotonic() - start < 5


@pytest.mark.parametrize("value", ["", "abc", "-1", "nan", "inf"])
def test_invalid_timeout_falls_back_to_default(monkeypatch, value):
    monkeypatch.setenv("API_TIMEOUT", value)
    assert api_client.api_timeout() == api_client.DEFAULT_TIMEOUT


def test_both_languages_have_the_same_texts():
    assert TEXTS["id"].keys() == TEXTS["en"].keys()
    assert TEXTS["id"]["errors"].keys() == TEXTS["en"]["errors"].keys()
    assert set(api_client.STATUS_CODES.values()) <= TEXTS["id"]["errors"].keys()
