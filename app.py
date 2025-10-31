from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import streamlit as st

# ensure src on path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from agegender.predict import Predictor
from agegender.labels import AGE_BIN_LABELS
from agegender.insight_backend import InsightPredictor

st.set_page_config(page_title="Age & Gender Predictor", page_icon="🧠", layout="centered")

# --- Styles ---
st.markdown(
    """
    <style>
    .title {font-size:28px; font-weight:800; background: linear-gradient(90deg,#7c3aed,#06b6d4); -webkit-background-clip: text; color: transparent;}
    .card {background-color:#0f172a; border:1px solid #1f2937; border-radius:12px; padding:16px;}
    .pill {display:inline-block; padding:6px 10px; border-radius:999px; border:1px solid #374151; color:#9ca3af; font-size:12px;}
    .ok {color:#22c55e}
    .warn {color:#f59e0b}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="title">Age & Gender Predictor (MobileNetV2)</div>', unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.header("Settings")
backend = st.sidebar.selectbox("Backend", options=["InsightFace (zero-training)", "MobileNet (checkpoint)"])
calibrate_child = st.sidebar.checkbox("Child-aware age calibration (0–20)", value=True)
cal_strength = st.sidebar.slider("Calibration strength (youth)", min_value=0.0, max_value=1.0, value=0.6, step=0.05)
smooth_sigma = st.sidebar.slider("Age smoothing sigma (InsightFace)", min_value=2, max_value=20, value=7, step=1)
tta_flip = st.sidebar.checkbox("Flip TTA (stabilize)", value=True)
pad = st.sidebar.slider("Face crop padding (MobileNet)", min_value=0.0, max_value=0.5, value=0.25, step=0.05)
checkpoint_file = None
if backend.startswith("MobileNet"):
    checkpoint_file = st.sidebar.file_uploader("Checkpoint (.pt)", type=["pt"], help="Trained MobileNetV2 checkpoint (from train.py)")
image_size = st.sidebar.select_slider("Image Size", options=[160, 192, 224, 256], value=224)
use_camera = st.sidebar.checkbox("Use camera input", value=False, help="Capture from webcam (single snapshot)")

@st.cache_resource(show_spinner=False)
def load_predictor_from_bytes(buf: bytes, image_size: int) -> Predictor | None:
    try:
        tmp = BASE_DIR / "checkpoints.runtime"
        tmp.mkdir(parents=True, exist_ok=True)
        ckpt_path = tmp / "uploaded.pt"
        ckpt_path.write_bytes(buf)
        return Predictor(ckpt_path, image_size=image_size)
    except Exception as e:
        st.sidebar.error(f"Failed to load checkpoint: {e}")
        return None

# --- Input ---
img: Image.Image | None = None
if use_camera:
    cam = st.camera_input(
        "Camera",
        help="Take a picture to analyze",
        disabled=(backend.startswith("MobileNet") and checkpoint_file is None),
    )
    if cam is not None:
        try:
            img = Image.open(io.BytesIO(cam.getvalue())).convert("RGB")
        except Exception as e:
            st.error(f"Error processing camera image: {e}")
            st.warning("Please try taking the picture again")
            img = None
else:
    up = st.file_uploader("Upload an image", type=["jpg","jpeg","png"], accept_multiple_files=False)
    if up is not None:
        try:
            file_bytes = up.read()
            img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        except Exception as e:
            st.error(f"Error loading image: {e}")
            st.warning("Please try uploading a different image")
            img = None

# --- Predictor ---
predictor_m: Predictor | None = None
predictor_i: InsightPredictor | None = None
if backend.startswith("MobileNet"):
    if checkpoint_file is not None:
        with st.spinner("Loading MobileNet checkpoint..."):
            predictor_m = load_predictor_from_bytes(checkpoint_file.getvalue(), image_size=image_size)
    else:
        st.info("Upload a trained checkpoint (.pt) in the sidebar to enable MobileNet predictions.")
else:
    # InsightFace zero-training path
    try:
        predictor_i = InsightPredictor()
    except Exception as e:
        st.error(f"InsightFace backend not available: {e}")


# --- Inference ---
if img is not None and (predictor_m is not None or predictor_i is not None):
    with st.spinner("Predicting..."):
        if predictor_m is not None:
            out = predictor_m.predict_image(
                img,
                calibrate=calibrate_child,
                pad=pad,
                calibrate_strength=cal_strength,
                tta_flip=tta_flip,
            )
        else:
            out = predictor_i.predict_image(
                img,
                calibrate=calibrate_child,
                smooth_sigma=float(smooth_sigma),
            )  # type: ignore[union-attr]
    # Draw bbox
    disp_img = img.copy()
    if out.get("bbox"):
        draw = ImageDraw.Draw(disp_img)
        x1,y1,x2,y2 = out["bbox"]
        draw.rectangle([x1,y1,x2,y2], outline=(34,197,94), width=4)
    st.image(disp_img, caption="Detected face", use_column_width=True)

    # Results
    gender_label = out["gender_label"]
    age_label = out["age_label"]
    st.markdown(f"**Gender:** {gender_label}")
    st.markdown(f"**Age Range:** {age_label}")

    # Bars
    gprob = out.get("gender_probs") or []
    aprob = out.get("age_probs") or []
    if gprob:
        st.write("Gender confidence")
        col1, col2 = st.columns(2)
        with col1:
            st.progress(float(gprob[0]))
            st.caption("Male")
        with col2:
            st.progress(float(gprob[1]))
            st.caption("Female")
    if aprob:
        st.write("Age range confidence")
        for i, p in enumerate(aprob):
            st.progress(float(p), text=AGE_BIN_LABELS[i])

elif img is not None and predictor_m is None and predictor_i is None:
    st.warning("Please select a backend and provide a checkpoint (for MobileNet) or ensure InsightFace is installed.")

st.markdown("---")
st.caption("Tip: Train quickly by freezing the backbone: `python train.py --freeze-backbone --epochs 5`.")
