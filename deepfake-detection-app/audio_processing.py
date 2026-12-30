"""
Audio extraction, log-mel for the CNN head, metrics, and publication-style plots.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any, Dict, Optional, Tuple

import cv2
import librosa
import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np

SR = 16000


def extract_wav_16k_mono(video_path: str) -> Tuple[Optional[str], Optional[str]]:
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-f",
        "wav",
        wav_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        try:
            os.remove(wav_path)
        except OSError:
            pass
        return None, f"Audio extraction failed ({e})."
    if os.path.getsize(wav_path) < 200:
        try:
            os.remove(wav_path)
        except OSError:
            pass
        return None, "No usable audio stream."
    return wav_path, None


def extract_wav_with_fallback(video_path: str) -> Tuple[Optional[str], Optional[str]]:
    wav, err = extract_wav_16k_mono(video_path)
    if wav is not None:
        return wav, None
    wav2, err2 = try_moviepy_extract(video_path)
    if wav2 is not None:
        return wav2, None
    return None, err or err2 or "Audio not available."


def cleanup_path(path: str | None) -> None:
    if path and os.path.isfile(path):
        try:
            os.remove(path)
        except OSError:
            pass


def try_moviepy_extract(video_path: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        from moviepy import VideoFileClip  # type: ignore
    except ImportError:
        try:
            from moviepy.editor import VideoFileClip  # type: ignore
        except ImportError:
            return None, "moviepy not installed; using ffmpeg only."

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    clip = None
    try:
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            return None, "No audio stream in video."
        clip.audio.write_audiofile(
            wav_path, fps=SR, nbytes=2, codec="pcm_s16le", logger=None
        )
        return wav_path, None
    except Exception as e:
        cleanup_path(wav_path)
        return None, str(e)
    finally:
        if clip is not None:
            clip.close()


def y_to_log_mel(y: np.ndarray, sr: int = SR, target_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """Log-mel resized for `audio_model.h5` (128×128, channels-last ready)."""
    if len(y) < 1024:
        y = np.pad(y.astype(np.float32), (0, 1024 - len(y)), mode="reflect")
    hop = 160
    n_fft = 512
    fmax = float(min(7600, sr // 2 - 1))
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        n_fft=n_fft,
        hop_length=hop,
        fmin=20.0,
        fmax=fmax,
    )
    mel_db = librosa.power_to_db(mel + 1e-10, ref=np.max)
    mel_db = mel_db.astype(np.float32)
    mn, mx = mel_db.min(), mel_db.max()
    mel_db = (mel_db - mn) / (float(mx - mn) + 1e-6)
    return cv2.resize(mel_db, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)


def compute_audio_metrics(y: np.ndarray, sr: int) -> Dict[str, float]:
    y64 = y.astype(np.float64)
    dur = float(len(y64) / max(sr, 1))
    rms = float(np.sqrt(np.mean(np.square(y64)) + 1e-18))
    rms_db = 20.0 * float(np.log10(max(rms, 1e-10)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]))
    sc = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    return {
        "duration_s": dur,
        "rms_linear": rms,
        "rms_dbfs": rms_db,
        "zcr": zcr,
        "spectral_centroid_hz": sc,
    }


def make_audio_dashboard_figure(y: np.ndarray, sr: int) -> plt.Figure:
    """Stacked research view: waveform, mel, chroma, RMS envelope."""
    if len(y) < 1024:
        y = np.pad(y.astype(np.float32), (0, 1024 - len(y)), mode="reflect")
    hop_mel = 160
    n_fft = 512
    fmax = float(min(7600, sr // 2 - 1))

    fig, axes = plt.subplots(4, 1, figsize=(10, 10.2), constrained_layout=True)
    t = np.arange(len(y)) / float(sr)
    axes[0].plot(t, y, color="#2563eb", linewidth=0.35)
    axes[0].set_title("Waveform (16 kHz mono)")
    axes[0].set_xlim(0, max(t[-1], 1e-6))
    axes[0].set_ylabel("Amplitude")

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=128, n_fft=n_fft, hop_length=hop_mel, fmin=20.0, fmax=fmax
    )
    mel_db = librosa.power_to_db(mel + 1e-10, ref=np.max)
    librosa.display.specshow(
        mel_db, x_axis="time", y_axis="mel", sr=sr, hop_length=hop_mel, ax=axes[1], cmap="magma"
    )
    axes[1].set_title("Log-mel spectrogram (speech-tuned STFT)")

    chrom = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=256)
    librosa.display.specshow(chrom, x_axis="time", y_axis="chroma", sr=sr, hop_length=256, ax=axes[2], cmap="viridis")
    axes[2].set_title("Chroma (harmonic / tonal structure)")

    hop_rms = max(1, int(sr * 0.02))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_rms)[0]
    rms_t = librosa.times_like(rms, sr=sr, hop_length=hop_rms)
    axes[3].fill_between(rms_t, 10 * np.log10(rms + 1e-10), color="#059669", alpha=0.85)
    axes[3].set_title("Short-time RMS (dB)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("dB")
    return fig


def make_fusion_bar_figure(
    p_video: float,
    p_audio: float,
    p_final: float,
    audio_trained: bool,
    audio_stream_ok: bool = True,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    if not audio_stream_ok:
        labels = ["Video\nP(fake)"]
        vals = [p_video]
        colors = ["#4f46e5"]
        ax.bar(labels, vals, color=colors, width=0.45, edgecolor="white", linewidth=1.5)
        ax.set_title("Video-only (no audio in file)")
    else:
        labels = ["Video\nP(fake)", "Audio\nP(fake)", "Fused\nP(fake)"]
        vals = [p_video, p_audio, p_final]
        colors = ["#4f46e5", "#0891b2", "#0f766e"]
        bars = ax.bar(labels, vals, color=colors, width=0.52, edgecolor="white", linewidth=1.5)
        if not audio_trained:
            bars[1].set_alpha(0.35)
        ax.set_title("Multimodal fusion overview")
    ax.set_ylim(0, 1.02)
    ax.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.axhline(0.6, color="#ea580c", linestyle=":", linewidth=1.2, alpha=0.85, label="Video FAKE cutoff (0.6)")
    ax.set_ylabel("Probability")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def extract_audio_visual_bundle(
    video_path: str,
) -> Tuple[Optional[np.ndarray], Optional[plt.Figure], Optional[Dict[str, float]], Optional[str]]:
    """
    Returns (mel_128x128, dashboard_figure, metrics_dict, error).
    On failure: (None, None, None, err).
    """
    wav, err = extract_wav_with_fallback(video_path)
    if wav is None:
        return None, None, None, err or "Audio not available."
    try:
        y, _ = librosa.load(wav, sr=SR, mono=True)
        mel = y_to_log_mel(y, SR)
        dash = make_audio_dashboard_figure(y, SR)
        metrics = compute_audio_metrics(y, SR)
        return mel, dash, metrics, None
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass


def fuse_multimodal_scores(p_video: float, p_audio: float, audio_trained: bool) -> Tuple[float, str]:
    """
    Combine video and audio P(fake). Without a trained audio head, trust video only.
    With audio head: weighted blend (slightly favors video stability).
    """
    if not audio_trained:
        return p_video, "Fused = **video only** (no `audio_model.h5` found or failed to load)."
    w_v, w_a = 0.62, 0.38
    p = w_v * p_video + w_a * p_audio
    return p, f"Fused = **{w_v:.0%}**·video + **{w_a:.0%}**·audio (learned audio head active)."


def format_metrics_markdown(m: Dict[str, float]) -> str:
    return (
        f"| Metric | Value |\n|------|------|\n"
        f"| Duration | **{m['duration_s']:.2f}** s |\n"
        f"| RMS level | **{m['rms_dbfs']:.1f}** dBFS (linear {m['rms_linear']:.4f}) |\n"
        f"| Zero-crossing rate | **{m['zcr']:.4f}** |\n"
        f"| Spectral centroid (mean) | **{m['spectral_centroid_hz']:.0f}** Hz |\n"
    )
