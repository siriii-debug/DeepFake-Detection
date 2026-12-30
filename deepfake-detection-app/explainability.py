"""
Grad-CAM over the `mixed10` InceptionV3 layer (when reachable in the graph)
and temporal relevance from per-frame Grad-CAM peak intensity.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import tensorflow as tf


def _find_layer_named(model: keras.Model, name: str):
    """Depth-first search for a layer by name inside nested / wrapped models."""
    stack = list(model.layers)
    while stack:
        layer = stack.pop()
        if layer.name == name:
            return layer
        if hasattr(layer, "layers"):
            stack.extend(layer.layers)
        if hasattr(layer, "layer") and hasattr(layer.layer, "layers"):
            stack.extend(layer.layer.layers)
    return None


def _try_build_grad_submodel(model: keras.Model, conv_layer: keras.layers.Layer):
    """Build Model(inputs=model.input, outputs=[conv, logits]) if graph connects."""
    try:
        return keras.Model(model.input, [conv_layer.output, model.output])
    except Exception:
        return None


def grad_cam_heatmap(
    grad_submodel: keras.Model,
    preprocessed_sequence: np.ndarray,
    frame_index: int,
    face_bgr: np.ndarray,
    pred_scalar: float,
) -> np.ndarray:
    """
    Compute Grad-CAM for one timestep, resize heatmap to face_bgr, overlay JET colormap.
    preprocessed_sequence: (1, T, 299, 299, 3) float32 after preprocess_input.
    """
    x = tf.convert_to_tensor(preprocessed_sequence, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        conv_out, preds = grad_submodel(x)
        # Scalar output: maximize logit for observed class (FAKE if pred >= 0.5 else REAL)
        target = preds[0, 0]
        if pred_scalar < 0.5:
            target = 1.0 - target
        loss = target

    grads = tape.gradient(loss, conv_out)
    if grads is None:
        return face_bgr.copy()

    # conv_out may be (1, T, h, w, c) for TimeDistributed CNN or (1, h, w, c) for flat CNN
    if len(conv_out.shape) == 5:
        conv_t = conv_out[:, frame_index, ...]
        grad_t = grads[:, frame_index, ...]
    else:
        conv_t = conv_out
        grad_t = grads
    # Channel weights (global average pool of gradients), broadcast over H×W
    weights = tf.reduce_mean(grad_t, axis=tuple(range(1, len(grad_t.shape) - 1)), keepdims=True)
    cam = tf.reduce_sum(weights * conv_t, axis=-1)
    cam = tf.nn.relu(cam[0])
    cam = cam.numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    heatmap = cv2.resize(cam, (face_bgr.shape[1], face_bgr.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(face_bgr, 0.55, heatmap_color, 0.45, 0)
    return overlay


def build_grad_submodel_or_none(model: keras.Model, layer_name: str = "mixed10") -> Optional[keras.Model]:
    conv = _find_layer_named(model, layer_name)
    if conv is None:
        return None
    return _try_build_grad_submodel(model, conv)


def compute_gradcam_gallery_and_weights(
    original_frames_bgr: List[np.ndarray],
    preprocessed_sequence: np.ndarray,
    p_fake: float,
    grad_submodel: Optional[keras.Model],
) -> Tuple[List[np.ndarray], List[float], Optional[plt.Figure]]:
    """
    Returns RGB images for gallery, normalized temporal weights, matplotlib figure or None.
    """
    n = len(original_frames_bgr)
    overlays_bgr: List[np.ndarray] = []
    intensities: List[float] = []

    if grad_submodel is None:
        for f in original_frames_bgr:
            overlays_bgr.append(f.copy())
            intensities.append(1.0 / max(n, 1))
    else:
        for i in range(n):
            oh = grad_cam_heatmap(grad_submodel, preprocessed_sequence, i, original_frames_bgr[i], p_fake)
            overlays_bgr.append(oh)
            gray = cv2.cvtColor(oh, cv2.COLOR_BGR2GRAY)
            intensities.append(float(np.max(gray)))

    total = sum(intensities) or 1.0
    weights = [v / total for v in intensities]

    fig = None
    if n > 0:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(range(1, n + 1), weights, color="steelblue")
        ax.set_xlabel("Frame index")
        ax.set_ylabel("Relative importance (Grad-CAM peak proxy)")
        ax.set_title("Temporal relevance (post-hoc heuristic)")
        fig.tight_layout()

    rgb_gallery = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in overlays_bgr]
    return rgb_gallery, weights, fig
