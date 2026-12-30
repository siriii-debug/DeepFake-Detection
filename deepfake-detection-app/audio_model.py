"""
Lightweight audio fake detector (separate from the main video model).

Train your own model and save as `audio_model.h5` with:
  - Input shape (128, 128, 1) log-mel spectrogram (channels last)
  - Single sigmoid output: P(fake)

If the file is missing, `predict_audio_fake` returns 0.5 (uncertain).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import keras
import numpy as np

AUDIO_MODEL_PATH = os.environ.get("AUDIO_MODEL_PATH", "audio_model.h5")

_audio_cache: dict = {"path": None, "model": None, "ok": False}


def load_audio_model(path: str | None = None) -> Tuple[Optional[keras.Model], bool]:
    p = os.path.abspath(path or AUDIO_MODEL_PATH)
    if _audio_cache["path"] == p and _audio_cache["model"] is not None:
        return _audio_cache["model"], _audio_cache["ok"]
    if p and os.path.isfile(p):
        try:
            m = keras.models.load_model(p)
            _audio_cache.update(path=p, model=m, ok=True)
            return m, True
        except Exception:
            _audio_cache.update(path=p, model=None, ok=False)
            return None, False
    _audio_cache.update(path=p, model=None, ok=False)
    return None, False


def predict_audio_fake(mel: np.ndarray, path: str | None = None) -> float:
    """
    mel: shape (128, 128) or (128, 128, 1), float32 normalized for the network.
    Returns P(fake) in [0,1], or 0.5 if no trained weights are available.
    """
    model, ok = load_audio_model(path)
    if not ok or model is None:
        return 0.5
    x = mel.astype(np.float32)
    if x.ndim == 2:
        x = np.expand_dims(x, -1)
    x = np.expand_dims(x, 0)
    out = model.predict(x, verbose=0)
    return float(np.ravel(out)[0])


def build_audio_cnn_for_training(input_shape=(128, 128, 1)) -> keras.Model:
    """
    Example architecture to train offline and save as audio_model.h5.
    Not used at inference unless you save weights to AUDIO_MODEL_PATH.
    """
    inp = keras.layers.Input(shape=input_shape, name="mel_in")
    x = keras.layers.Conv2D(16, 3, activation="relu", padding="same")(inp)
    x = keras.layers.MaxPool2D(2)(x)
    x = keras.layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = keras.layers.MaxPool2D(2)(x)
    x = keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(1, activation="sigmoid", name="p_fake")(x)
    return keras.Model(inp, out, name="audio_fake_detector")
