"""
Deepfake detection Gradio app: video upload, explainability, robustness,
audio-visual fusion, and live webcam analysis.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import cv2
import dlib
import gradio as gr
import numpy as np
from keras.models import load_model

import audio_processing
from audio_model import load_audio_model, predict_audio_fake
import explainability
import robustness
from video_processing import (
    MAX_FRAMES,
    detect_face_bbox_live,
    frames_to_model_input,
    predict_on_batch,
    predict_video,
    predict_video_with_preprocessed,
    validate_mp4_upload,
    webcam_frame_to_bgr_uint8,
)

# --- Constants & model load (unchanged paths) ---
model_path = "deepfake_detection_model.h5"
model = load_model(model_path)
detector = dlib.get_frontal_face_detector()

# Grad-CAM submodel built once (cached) — may be None if `mixed10` is unreachable
GRAD_SUBMODEL = explainability.build_grad_submodel_or_none(model, layer_name="mixed10")


def _prediction_html(label: str, confidence: float) -> str:
    if label == "FAKE":
        accent, bg, border = "#dc2626", "linear-gradient(145deg, #fef2f2 0%, #fee2e2 100%)", "rgba(220,38,38,0.35)"
    else:
        accent, bg, border = "#16a34a", "linear-gradient(145deg, #f0fdf4 0%, #dcfce7 100%)", "rgba(22,163,74,0.35)"
    return f"""<div class="pred-card" style="background:{bg};border:1px solid {border};
        border-radius:16px;padding:1.25rem 1.5rem;text-align:center;
        box-shadow:0 4px 24px rgba(0,0,0,0.06);">
        <div style="font-size:0.75rem;letter-spacing:0.12em;text-transform:uppercase;color:#64748b;margin-bottom:0.35rem;">Verdict</div>
        <div style="color:{accent};font-size:2rem;font-weight:800;letter-spacing:-0.02em;">{label}</div>
        <div style="margin-top:0.75rem;font-size:1.05rem;color:#334155;">
            Confidence <strong style="color:{accent};">{confidence:.1%}</strong>
        </div></div>"""


def _comparison_html(
    lo: str,
    co: float,
    pfo: float,
    lp: str,
    cp: float,
    pfp: float,
    pert_name: str,
) -> str:
    orig = (
        "<div style='flex:1;min-width:200px;background:linear-gradient(145deg,#eef2ff,#e0e7ff);"
        "border-radius:14px;padding:1.1rem 1.25rem;box-shadow:0 2px 12px rgba(0,0,0,0.06);"
        "border:1px solid rgba(99,102,241,0.25);'>"
        "<div style='font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;color:#4338ca;margin-bottom:0.4rem;'>Original</div>"
        f"<div style='font-size:1.5rem;font-weight:800;color:#1e1b4b;'>{lo}</div>"
        f"<div style='margin-top:0.5rem;color:#312e81;font-size:0.95rem;'>Confidence <b>{co:.1%}</b> · P(fake) <b>{pfo:.3f}</b></div></div>"
    )
    pert = (
        "<div style='flex:1;min-width:200px;background:linear-gradient(145deg,#fff7ed,#ffedd5);"
        "border-radius:14px;padding:1.1rem 1.25rem;box-shadow:0 2px 12px rgba(234,88,12,0.12);"
        "border:1px solid rgba(234,88,12,0.25);'>"
        f"<div style='font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;color:#c2410c;margin-bottom:0.4rem;'>"
        f"Perturbed · {pert_name}</div>"
        f"<div style='font-size:1.5rem;font-weight:800;color:#9a3412;'>{lp}</div>"
        f"<div style='margin-top:0.5rem;color:#7c2d12;font-size:0.95rem;'>Confidence <b>{cp:.1%}</b> · P(fake) <b>{pfp:.3f}</b></div></div>"
    )
    return (
        "<div style='display:flex;gap:1rem;justify-content:center;flex-wrap:wrap;align-items:stretch'>"
        f"{orig}{pert}</div>"
    )


def display_frames_and_prediction(
    video_file: Any,
    explain_pred: bool,
) -> Tuple[Any, ...]:
    """
    Main Home-tab endpoint: extracted frames, prediction HTML, confidence text,
    and explainability gallery + temporal plot only when `explain_pred` is True.
    """
    err = validate_mp4_upload(video_file)
    if err:
        empty = []
        err_html = (
            "<div style='padding:1rem 1.25rem;border-radius:12px;background:#fef2f2;"
            "border:1px solid #fecaca;color:#991b1b;font-weight:500;'>"
            f"{err}</div>"
        )
        return (empty, err_html, "", empty, None)

    video_path = video_file.name if hasattr(video_file, "name") else video_file

    if explain_pred:
        frames_bgr, label, conf, p_fake, pre = predict_video_with_preprocessed(
            model, video_path, detector
        )
        gal_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        pred_html = _prediction_html(label, conf)
        conf_txt = f"Confidence: {conf:.2%} (P(fake)={p_fake:.3f})"

        rgb_gc, _weights, fig = explainability.compute_gradcam_gallery_and_weights(
            frames_bgr, pre, p_fake, GRAD_SUBMODEL
        )
        return gal_rgb, pred_html, conf_txt, rgb_gc, fig

    # Fast path without Grad-CAM
    frames_bgr, label, conf, p_fake = predict_video(model, video_path, detector)
    gal_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    pred_html = _prediction_html(label, conf)
    conf_txt = f"Confidence: {conf:.2%} (P(fake)={p_fake:.3f})"
    return gal_rgb, pred_html, conf_txt, [], None


def run_robustness_test(video_file: Any, perturbation: str) -> Tuple[str, str]:
    """
    Original vs perturbed predictions; deletes temporary perturbed video after use.
    """
    err = validate_mp4_upload(video_file)
    if err:
        return (
            "<div style='padding:1rem 1.25rem;border-radius:12px;background:#fef2f2;"
            f"border:1px solid #fecaca;color:#991b1b;'>{err}</div>",
            "",
        )

    path = video_file.name if hasattr(video_file, "name") else video_file
    try:
        _, lo, co, pfo = predict_video(model, path, detector)
        pert_path = robustness.apply_perturbation(path, perturbation)
        try:
            _frames_p, lp, cp, pfp = predict_video(model, pert_path, detector)
        finally:
            if os.path.isfile(pert_path):
                try:
                    os.remove(pert_path)
                except OSError:
                    pass

        names = {
            "jpeg_q50": "JPEG Q50",
            "gaussian_blur_5": "Gaussian blur 5×5",
            "gaussian_blur_7": "Gaussian blur 7×7",
            "fps_half": "Half frame rate",
        }
        html = _comparison_html(lo, co, pfo, lp, cp, pfp, names.get(perturbation, perturbation))
        summary = f"Original: {lo} ({co:.2%}) | Perturbed: {lp} ({cp:.2%})"
        return html, summary
    except Exception as e:
        return (
            "<div style='padding:1rem 1.25rem;border-radius:12px;background:#fef2f2;"
            f"border:1px solid #fecaca;color:#991b1b;'>Robustness test failed: {e}</div>",
            "",
        )


def run_audio_visual(video_file: Any) -> Tuple[str, Any, Any, str]:
    """
    Video + rich audio analysis (dashboard plot, metrics) + weighted fusion bar chart.
    """
    err = validate_mp4_upload(video_file)
    if err:
        return f"**Error:** {err}", None, None, ""

    path = video_file.name if hasattr(video_file, "name") else video_file
    _, audio_trained = load_audio_model()
    _frames_bgr, label, conf, p_video = predict_video(model, path, detector)

    mel, dashboard_fig, metrics, audio_err = audio_processing.extract_audio_visual_bundle(path)
    if mel is None:
        note = audio_err or "Unknown audio error."
        fusion_fig = audio_processing.make_fusion_bar_figure(
            p_video, 0.0, p_video, False, audio_stream_ok=False
        )
        scores = (
            f"## Multimodal summary\n\n**Video head:** {label} · confidence **{conf:.1%}**\n\n"
            f"| | P(fake) |\n|---|:---:|\n| **Video** | {p_video:.3f} |\n"
            f"| **Audio** | — |\n| **Fused** | **{p_video:.3f}** (video-only) |\n\n"
            f"**Audio track:** not usable — _{note}_\n"
        )
        return scores, None, fusion_fig, note

    p_audio = predict_audio_fake(mel)
    p_final, fusion_note = audio_processing.fuse_multimodal_scores(p_video, p_audio, audio_trained)
    fusion_fig = audio_processing.make_fusion_bar_figure(
        p_video, p_audio, p_final, audio_trained, audio_stream_ok=True
    )
    metrics_md = audio_processing.format_metrics_markdown(metrics)
    ph = "*(placeholder — train and save `audio_model.h5` to activate the audio head)*" if not audio_trained else ""
    fused_hint = "Likely **FAKE**" if p_final >= 0.6 else "Below typical FAKE cutoff on fused score"
    scores = (
        f"## Multimodal summary\n\n**Video head:** {label} · **{conf:.1%}** confidence on that head.\n\n"
        f"| Branch | P(fake) |\n|---|:---:|\n| **Video** | {p_video:.3f} |\n"
        f"| **Audio** | {p_audio:.3f} {ph} |\n| **Fused** | **{p_final:.3f}** → {fused_hint} |\n\n"
        f"{fusion_note}\n\n### Acoustic signal metrics\n{metrics_md}"
    )
    return scores, dashboard_fig, fusion_fig, ""


def _init_live_state() -> Dict[str, Any]:
    return {"faces": [], "lines": []}


def process_webcam_frame(
    image: Optional[np.ndarray],
    state: Optional[Dict[str, Any]],
) -> Tuple[Optional[np.ndarray], str, str, Dict[str, Any]]:
    """
    Streaming callback: normalize webcam dtype/range, robust face box, buffer 10 crops, infer.
    """
    state = state or _init_live_state()
    if image is None:
        return None, "Start the webcam stream.", "", state

    bgr = webcam_frame_to_bgr_uint8(image)
    box = detect_face_bbox_live(bgr, detector)

    display_bgr = bgr.copy()
    if box is None:
        cv2.putText(
            display_bgr,
            "No face detected",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        mx = float(np.max(bgr)) if bgr.size else 0.0
        hint = (
            " Frame looks very dark — try more light on your face."
            if mx < 12.0
            else " Center your face, move a bit closer, or try a brighter room."
        )
        out_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
        msg = "No face in this frame — dlib + Haar both missed." + hint
        return out_rgb, msg, "\n".join(state["lines"]), state

    x1, y1, x2, y2 = box
    hh, ww = bgr.shape[:2]
    pad_w = max(2, int(0.06 * (x2 - x1)))
    pad_h = max(2, int(0.06 * (y2 - y1)))
    x1, y1 = max(0, x1 - pad_w), max(0, y1 - pad_h)
    x2, y2 = min(ww - 1, x2 + pad_w), min(hh - 1, y2 + pad_h)
    cv2.rectangle(display_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        out_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
        return out_rgb, "Empty face crop.", "\n".join(state["lines"]), state

    crop_r = cv2.resize(crop, (299, 299))
    state["faces"].append(crop_r)
    state["faces"] = state["faces"][-MAX_FRAMES:]

    status = f"Buffer: {len(state['faces'])}/{MAX_FRAMES} face frames."
    if len(state["faces"]) >= MAX_FRAMES:
        batch, _ = frames_to_model_input(list(state["faces"]))
        p_fake = predict_on_batch(model, batch)
        state["lines"].append(f"P(fake)={p_fake:.3f}")
        state["lines"] = state["lines"][-20:]
        status = f"**Live P(fake): {p_fake:.3f}** — {('Likely FAKE' if p_fake >= 0.6 else 'Likely REAL')}"

    out_rgb = cv2.cvtColor(display_bgr, cv2.COLOR_BGR2RGB)
    hist = "\n".join(state["lines"]) if state["lines"] else "(no predictions yet)"
    return out_rgb, status, hist, state


# --- UI theme: soft indigo/slate with custom hero + spacing ---
_APP_CSS = """
.app-hero-wrap { margin-bottom: 0.35rem; }
.app-hero {
    text-align: center;
    padding: 2rem 1.5rem 1.85rem;
    border-radius: 20px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 48%, #4338ca 100%);
    color: #f8fafc;
    box-shadow: 0 18px 50px rgba(15, 23, 42, 0.32);
}
.app-hero h1 {
    margin: 0;
    font-size: clamp(1.45rem, 3.8vw, 2.05rem);
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.15;
}
.app-hero .sub {
    margin: 1rem auto 0;
    max-width: 42rem;
    font-size: 0.98rem;
    opacity: 0.9;
    line-height: 1.65;
}
.app-foot {
    text-align: center;
    color: #94a3b8;
    font-size: 0.78rem;
    margin-top: 1.5rem;
    padding: 0.5rem 0 0.25rem;
}
"""

_APP_THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    neutral_hue="slate",
    spacing_size="md",
    radius_size="lg",
).set(
    body_background_fill="repeating-linear-gradient(180deg, #eef2f7, #eef2f7 24px, #e8ecf4 24px, #e8ecf4 48px)",
    block_border_width="0px",
    block_shadow="0 1px 3px rgba(15,23,42,0.06)",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_700",
    button_large_radius="*radius_lg",
)

# --- Gradio layout: tabbed research UI ---
with gr.Blocks(
    theme=_APP_THEME,
    css=_APP_CSS,
    title="Deepfake Detection Lab",
    fill_width=True,
) as demo:
    gr.HTML(
        '<div class="app-hero-wrap"><div class="app-hero">'
        "<h1>Deepfake Detection Lab</h1>"
        '<p class="sub">Upload an <strong>.mp4</strong> for batch face analysis, enable <strong>Explain</strong> for '
        "Grad-CAM evidence, stress-test with <strong>Robustness</strong>, fuse <strong>Audio–Visual</strong> scores, "
        "or run <strong>Live</strong> webcam inference — all in one place.</p></div></div>"
    )

    with gr.Tab("🏠 Home"):
        gr.Markdown(
            "Motion-rich face crops (up to 10) → **InceptionV3** + **RNN** → **FAKE** / **REAL** with confidence."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                gr.Markdown("##### Inputs")
                vid_home = gr.File(
                    label="MP4 video",
                    type="filepath",
                    file_types=[".mp4"],
                )
                explain_cb = gr.Checkbox(
                    label="Explain prediction (Grad-CAM + frame relevance)",
                    value=False,
                    info="Slower: fills the Explainability tab with heatmaps and a bar chart.",
                )
                home_btn = gr.Button("Run analysis", variant="primary", size="lg")
                gr.Markdown("---")
                gr.Examples(
                    examples=[
                        ["examples/abarnvbtwb.mp4", False],
                        ["examples/aapnvogymq.mp4", False],
                    ],
                    inputs=[vid_home, explain_cb],
                    label="Quick examples",
                )
            with gr.Column(scale=2):
                gr.Markdown("##### Results")
                home_gal = gr.Gallery(
                    label="Extracted face frames",
                    columns=5,
                    height=240,
                    object_fit="contain",
                    show_label=True,
                )
                with gr.Row():
                    home_pred = gr.HTML(label="Verdict")
                    home_conf = gr.Textbox(
                        label="Raw scores",
                        interactive=False,
                        lines=2,
                        max_lines=4,
                    )

    with gr.Tab("🧪 Explainability"):
        gr.Markdown(
            "Populated from **Home** when you tick *Explain prediction* and click **Run analysis**. "
            "Shows **Grad-CAM** (JET) on `mixed10` when the layer is reachable; otherwise raw crops. "
            "The bar chart ranks frames by **peak heatmap intensity** (temporal proxy)."
        )
        expl_gal = gr.Gallery(
            label="Grad-CAM overlays",
            columns=5,
            height=260,
            object_fit="contain",
        )
        expl_plot = gr.Plot(label="Temporal relevance")

    with gr.Tab("🛡️ Robustness"):
        gr.Markdown(
            "Compares **original** vs **temporarily perturbed** video (temp file deleted after inference). "
            "Use short clips for faster runs."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                vid_rob = gr.File(label="MP4 video", type="filepath", file_types=[".mp4"])
                pert_radio = gr.Radio(
                    choices=[
                        ("JPEG compression (quality 50)", "jpeg_q50"),
                        ("Gaussian blur 5×5", "gaussian_blur_5"),
                        ("Gaussian blur 7×7", "gaussian_blur_7"),
                        ("Half frame rate (skip every 2nd frame)", "fps_half"),
                    ],
                    value="jpeg_q50",
                    label="Perturbation",
                )
                rob_btn = gr.Button("Compare original vs perturbed", variant="primary", size="lg")
            with gr.Column(scale=2):
                rob_html = gr.HTML(label="Side-by-side verdict")
                rob_txt = gr.Textbox(label="One-line summary", interactive=False, lines=2)

    with gr.Tab("🔊 Audio–Visual"):
        gr.Markdown(
            "**Pipeline:** extract 16 kHz mono → **log-mel** (speech-tuned STFT) for the audio CNN → "
            "stacked **dashboard** (waveform, mel, chroma, RMS) → **weighted fusion** with the video head "
            "(62% / 38% when `audio_model.h5` is present; otherwise video-only). "
            "Needs **ffmpeg** or **moviepy** for demux."
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280):
                vid_av = gr.File(label="MP4 video", type="filepath", file_types=[".mp4"])
                av_btn = gr.Button("Run audio–visual analysis", variant="primary", size="lg")
            with gr.Column(scale=2):
                av_scores = gr.Markdown(value="*Run analysis for scores, metrics, and plots.*")
        av_dash = gr.Plot(label="Audio dashboard (waveform · mel · chroma · RMS)")
        av_fusion = gr.Plot(label="Fusion overview (video · audio · fused)")
        av_note = gr.Textbox(label="Notes / errors", interactive=False, lines=2)

    with gr.Tab("📹 Live"):
        gr.Markdown(
            "Allow **camera** access. Frames are normalized (fixes float **0–1** webcams), then **CLAHE** + "
            "optional **upscale** + **dlib** (upsample) and **OpenCV Haar** fallback locate your face. "
            "Stream cadence **~100 ms**; after **10** face crops the model runs on `(1,10,299,299,3)`."
        )
        live_state = gr.State(None)
        with gr.Row(equal_height=True):
            webcam_in = gr.Image(
                label="Webcam stream",
                sources="webcam",
                type="numpy",
                streaming=True,
                height=340,
                mirror_webcam=True,
            )
            live_out = gr.Image(label="Annotated preview", type="numpy", height=340)
        live_lbl = gr.Markdown(value="*Start the webcam stream — status appears here.*")
        live_hist = gr.Textbox(
            label="Recent P(fake) readings",
            lines=10,
            interactive=False,
        )

    home_btn.click(
        display_frames_and_prediction,
        inputs=[vid_home, explain_cb],
        outputs=[home_gal, home_pred, home_conf, expl_gal, expl_plot],
    )

    rob_btn.click(run_robustness_test, inputs=[vid_rob, pert_radio], outputs=[rob_html, rob_txt])

    av_btn.click(run_audio_visual, inputs=[vid_av], outputs=[av_scores, av_dash, av_fusion, av_note])

    webcam_in.stream(
        process_webcam_frame,
        inputs=[webcam_in, live_state],
        outputs=[live_out, live_lbl, live_hist, live_state],
        stream_every=0.1,
    )

app = demo


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
