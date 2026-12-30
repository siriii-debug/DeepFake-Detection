"""
Shared video face extraction and sequence prediction for upload and live paths.
"""
from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

import cv2
import dlib
import numpy as np
from keras.applications.inception_v3 import preprocess_input

# Constants aligned with original app.py
IMG_SIZE = (299, 299)
MOTION_THRESHOLD = 20
FRAME_SKIP = 2
MAX_FRAMES = 10


def extract_faces_from_frame(frame: np.ndarray, detector: Any) -> List[np.ndarray]:
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray_frame)
    resized_faces: List[np.ndarray] = []

    for face in faces:
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        crop_img = frame[y1:y2, x1:x2]
        if crop_img.size != 0:
            resized_face = cv2.resize(crop_img, IMG_SIZE)
            resized_faces.append(resized_face)

    return resized_faces


def process_frame(
    video_path: str,
    detector: Any,
    frame_skip: int,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    prev_frame = None
    frame_count = 0
    motion_frames: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []

    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_skip != 0:
            frame_count += 1
            continue

        faces = extract_faces_from_frame(frame, detector)
        all_faces.extend(faces)

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_frame is None:
            prev_frame = gray_frame
            frame_count += 1
            continue

        frame_diff = cv2.absdiff(prev_frame, gray_frame)
        motion_score = np.sum(frame_diff)

        if motion_score > MOTION_THRESHOLD and faces:
            motion_frames.extend(faces)

        prev_frame = gray_frame
        frame_count += 1

    cap.release()
    return motion_frames, all_faces


def select_well_distributed_frames(
    motion_frames: List[np.ndarray],
    all_faces: List[np.ndarray],
    no_of_frames: int,
) -> List[np.ndarray]:
    if len(motion_frames) >= no_of_frames:
        interval = len(motion_frames) // no_of_frames
        return [motion_frames[i * interval] for i in range(no_of_frames)]

    needed_frames = no_of_frames - len(motion_frames)

    if len(motion_frames) + len(all_faces) < no_of_frames:
        return motion_frames + all_faces

    interval = max(1, len(all_faces) // needed_frames)
    additional_faces = [all_faces[i * interval] for i in range(needed_frames)]

    combined_frames = motion_frames + additional_faces
    interval = max(1, len(combined_frames) // no_of_frames)
    return [combined_frames[i * interval] for i in range(no_of_frames)]


def extract_frames(
    no_of_frames: int,
    video_path: str,
    detector: Any,
    frame_skip: int = FRAME_SKIP,
) -> List[np.ndarray]:
    motion_frames, all_faces = process_frame(video_path, detector, frame_skip)
    return select_well_distributed_frames(motion_frames, all_faces, no_of_frames)


def frames_to_model_input(frames: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Pad to MAX_FRAMES, preprocess; returns (1, T, 299, 299, 3) float32 and original BGR list (unpadded length)."""
    original = frames.copy()
    while len(frames) < MAX_FRAMES:
        frames.append(np.zeros((299, 299, 3), dtype=np.uint8))
    frames = frames[:MAX_FRAMES]
    arr = np.array(frames)
    arr = preprocess_input(arr.astype(np.float32))
    return np.expand_dims(arr, axis=0), original


def predict_on_batch(model, input_data: np.ndarray) -> float:
    """Returns P(fake) from first scalar output."""
    prediction = model.predict(input_data, verbose=0)
    return float(prediction[0][0])


def label_from_p_fake(probability: float, threshold: float = 0.6) -> Tuple[str, float]:
    """Binary decision: FAKE if P(fake) >= threshold; confidence is the predicted class probability."""
    if probability >= threshold:
        return "FAKE", probability
    return "REAL", 1.0 - probability


def predict_video(
    model,
    video_path: str,
    detector: Any,
) -> Tuple[List[np.ndarray], str, float, float]:
    """Returns (original_frames_bgr, label, confidence_for_label, p_fake_raw)."""
    frames = extract_frames(MAX_FRAMES, video_path, detector)
    original_frames = frames.copy()
    input_data, _ = frames_to_model_input(frames)
    p_fake = predict_on_batch(model, input_data)
    label, conf = label_from_p_fake(p_fake)
    return original_frames, label, conf, p_fake


def predict_video_with_preprocessed(
    model,
    video_path: str,
    detector: Any,
) -> Tuple[List[np.ndarray], str, float, float, np.ndarray]:
    """Same as predict_video plus model input tensor for Grad-CAM."""
    frames = extract_frames(MAX_FRAMES, video_path, detector)
    original_frames = frames.copy()
    input_data, _ = frames_to_model_input(frames)
    p_fake = predict_on_batch(model, input_data)
    label, conf = label_from_p_fake(p_fake)
    return original_frames, label, conf, p_fake, input_data


def validate_mp4_upload(video_path: str | None, max_mb: int = 10) -> str | None:
    """Return error message or None if OK."""
    if video_path is None:
        return "No video uploaded!"
    path = video_path.name if hasattr(video_path, "name") else video_path
    if not isinstance(path, str) or not os.path.isfile(path):
        return "Invalid file path."
    if os.path.getsize(path) > max_mb * 1024 * 1024:
        return f"File size exceeds {max_mb} MB limit!"
    if not path.lower().endswith(".mp4"):
        return "Only .mp4 files are allowed!"
    return None


# --- Live webcam: normalize frames + robust face localization (dlib + Haar fallback) ---
_haar_face: Any = None


def _haar_cascade() -> Any:
    global _haar_face
    if _haar_face is None:
        _haar_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _haar_face


def webcam_frame_to_bgr_uint8(image: Any) -> np.ndarray:
    """
    Normalize Gradio webcam frames to BGR uint8.
    Handles float RGB in [0, 1] or [0, 255], uint8, grayscale, and RGBA.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = cv2.cvtColor(arr[..., 0], cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.asarray(arr, dtype=np.float32)
        mx = float(np.nanmax(arr)) if arr.size else 0.0
        if mx <= 1.5:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def detect_face_bbox_live(bgr: np.ndarray, detector: Any) -> Optional[Tuple[int, int, int, int]]:
    """
    Face box for streaming: CLAHE, optional upscale for small frames, dlib with upsample=1,
    then OpenCV Haar cascade. Coordinates mapped back to original resolution.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 2 or w < 2:
        return None

    scale = 1.0
    proc = gray
    if min(h, w) < 480:
        scale = 480.0 / float(min(h, w))
        proc = cv2.resize(gray, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)

    proc_vis = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(proc)

    rects = list(detector(proc_vis, 1))
    if rects:
        r = max(rects, key=lambda rect: rect.width() * rect.height())
        return (
            max(0, int(r.left() / scale)),
            max(0, int(r.top() / scale)),
            min(w - 1, int(r.right() / scale)),
            min(h - 1, int(r.bottom() / scale)),
        )

    haar = _haar_cascade()
    if haar.empty():
        return None
    faces = haar.detectMultiScale(
        proc_vis,
        scaleFactor=1.08,
        minNeighbors=3,
        minSize=(24, 24),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return None
    x, y, fw, fh = max(faces, key=lambda t: int(t[2]) * int(t[3]))
    x1 = max(0, int(round(x / scale)))
    y1 = max(0, int(round(y / scale)))
    x2 = min(w - 1, int(round((x + fw) / scale)))
    y2 = min(h - 1, int(round((y + fh) / scale)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)
