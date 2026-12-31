"""Praproses di aplikasi harus sama dengan praproses data latih."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import train_hand
from app.classifier import preprocess

SAMPLE = Path(__file__).resolve().parent.parent / "images" / "scissors.png"


@pytest.mark.parametrize("size", [(300, 200), (200, 300), (3000, 4000), (640, 480)])
def test_matches_training(size):
    img = Image.open(SAMPLE).resize(size)
    x = preprocess(img, (train_hand.H, train_hand.W))
    assert x.shape == (1, 160, 240, 3)
    np.testing.assert_array_equal(x[0], train_hand.fit(img))
