"""Streamlit app: concrete crack detection. Run with:  streamlit run app.py"""
import os
os.environ["KERAS_BACKEND"] = "torch"  # must be set before importing keras

from pathlib import Path

import joblib
import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "artifacts" / "crack_model.keras"
PREPROCESSING_PATH = ROOT / "artifacts" / "preprocessing.joblib"


@st.cache_resource
def load_artifacts():
    return keras.models.load_model(MODEL_PATH), joblib.load(PREPROCESSING_PATH)


def predict(model, tiles, size):
    """Crack probability for each PIL image."""
    batch = np.stack([np.asarray(t.resize((size, size), Image.BILINEAR), dtype=np.uint8) for t in tiles])
    return model.predict(batch, batch_size=64, verbose=0).ravel()


def scan_large_photo(model, image, tile, size, threshold):
    """Split a large photo into tiles, classify each and paint suspicious tiles red."""
    boxes = [(left, top, min(left + tile, image.width), min(top + tile, image.height))
             for top in range(0, image.height, tile) for left in range(0, image.width, tile)]
    # Skip thin slivers at the edges
    boxes = [b for b in boxes if b[2] - b[0] >= tile // 2 and b[3] - b[1] >= tile // 2]
    scores = predict(model, [image.crop(b) for b in boxes], size)
    overlay = np.array(image, dtype=float)
    for (left, top, right, bottom), score in zip(boxes, scores):
        if score >= threshold:
            overlay[top:bottom, left:right] = 0.6 * overlay[top:bottom, left:right] + 0.4 * np.array([255, 0, 0])
    return Image.fromarray(overlay.astype(np.uint8)), scores


st.set_page_config(page_title="Concrete Crack Detector", page_icon="🏗️")
st.title("🏗️ Concrete Crack Detector")
st.write("Upload a close-up photo of a concrete deck, wall or pavement. The model estimates whether it is cracked.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run the notebook first: it creates the 'artifacts' folder.")
    st.stop()

model, config = load_artifacts()
size = config["img_size"]

st.sidebar.header("Settings")
threshold = st.sidebar.slider("Decision threshold", 0.01, 0.99,
                              float(np.clip(config["threshold"], 0.01, 0.99)), 0.01,
                              help="Lower = fewer missed cracks, more false alarms.")
mode = st.sidebar.radio("Mode", ["Single patch", "Large photo (tile scan)"])
tile = st.sidebar.slider("Tile size (pixels)", 128, 1024, 256, 64) if mode.startswith("Large") else None
st.sidebar.caption(f"Model: {config['model_name']}")

uploaded = st.file_uploader("Image", type=["jpg", "jpeg", "png"])
examples = sorted((ROOT / "examples").glob("*.jpg"))
choice = st.selectbox("...or try a test-set example", ["-"] + [p.name for p in examples])
source = uploaded if uploaded else (ROOT / "examples" / choice if choice != "-" else None)

if source is not None:
    try:
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except OSError:
        st.error("This file is not a readable image.")
        st.stop()
    image.thumbnail((4000, 4000))
    if tile is None:
        score = float(predict(model, [image], size)[0])
        st.image(image, width=384)
        if score >= threshold:
            st.error(f"**CRACKED** (crack score {score:.1%}, threshold {threshold:.0%})")
        else:
            st.success(f"**NON-CRACKED** (crack score {score:.1%}, below the {threshold:.0%} threshold)")
        st.progress(min(max(score, 0.0), 1.0))
    else:
        if min(image.size) < tile // 2:
            st.warning("The photo is smaller than the tile. Use 'Single patch' mode.")
            st.stop()
        overlay, scores = scan_large_photo(model, image, tile, size, threshold)
        st.image(overlay)
        st.metric("Tiles flagged as cracked", f"{int((scores >= threshold).sum())} / {len(scores)}")

st.caption("Educational tool trained on SDNET2018. It does not replace a structural inspection.")
