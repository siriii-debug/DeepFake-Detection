"""
Video-level perturbations for robustness experiments (temporary MP4 output).
"""
from __future__ import annotations

import os
import tempfile

import cv2
import numpy as np


def apply_perturbation(video_path: str, mode: str) -> str:
    """
    Write a perturbed copy to a new temp .mp4 and return its path.
    Caller must delete the file after use.

    Modes:
      - jpeg_q50: re-encode each frame as JPEG quality 50 then decode
      - gaussian_blur_5 / gaussian_blur_7: spatial blur on each frame
      - fps_half: drop every 2nd frame when reading (halved temporal rate)
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if mode == "fps_half":
        out_fps = max(fps / 2.0, 1.0)
    else:
        out_fps = fps

    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, out_fps, (w, h))

    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if mode == "fps_half" and idx % 2 == 1:
            idx += 1
            continue
        idx += 1

        if mode == "jpeg_q50":
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
            if ok:
                frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        elif mode == "gaussian_blur_5":
            frame = cv2.GaussianBlur(frame, (5, 5), 0)
        elif mode == "gaussian_blur_7":
            frame = cv2.GaussianBlur(frame, (7, 7), 0)

        writer.write(frame)

    cap.release()
    writer.release()
    return out_path
