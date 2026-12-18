"""Streamlit interface for the SkinLesion AI research prototype.

Run from the project root:

    streamlit run app/app.py

EDUCATIONAL PROTOTYPE ONLY. Predictions must not be used for medical decisions.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import config  # noqa: E402
from src.inference import InvalidImageError, Predictor, available_models, validate_and_open  # noqa: E402

DISCLAIMER = (
    "**Experimental research prototype, not a medical device.** "
    "Predictions come from a student model trained on a small public dataset (PAD-UFES-20) "
    "and can be wrong. They must **not** be used to diagnose, treat or rule out any condition. "
    "If you are worried about a skin lesion, see a dermatologist."
)
MODEL_LABELS = {"mobilenetv2": "MobileNetV2 (transfer learning)", "custom_cnn": "Custom CNN (from scratch)"}

st.set_page_config(page_title="SkinLesion AI (research prototype)", page_icon="🔬", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(model_name: str) -> Predictor:
    return Predictor(model_name)


st.title("SkinLesion AI")
st.caption("CNN-based skin lesion classification · academic research prototype")
st.warning(DISCLAIMER, icon="⚠️")

models = available_models()
if not models:
    st.error(
        "No trained model found in `models/`. Train one first, for example:\n\n"
        "`python -m src.train --model mobilenetv2`"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", models, format_func=lambda m: MODEL_LABELS.get(m, m))
    st.markdown("**Classes**")
    for c in config.CLASS_NAMES:
        tag = " (malignant)" if c in config.MALIGNANT_CLASSES else ""
        st.markdown(f"- **{c}**: {config.CLASS_DESCRIPTIONS[c]}{tag}")
    st.caption("Dataset: PAD-UFES-20, CC BY 4.0. Pacheco et al., Data in Brief, 2020.")

uploaded = st.file_uploader(
    "Upload a close-up photo of a skin lesion (JPG or PNG, max 10 MB)",
    type=[e.lstrip(".") for e in config.ALLOWED_EXTENSIONS],
)

if uploaded is None:
    st.info("Upload an image to get started.")
    st.stop()

try:
    image = validate_and_open(uploaded.getvalue(), uploaded.name)
except InvalidImageError as exc:
    st.error(f"Invalid image: {exc}")
    st.stop()

col_img, col_res = st.columns([1, 1])
with col_img:
    st.image(image, caption=f"{uploaded.name} ({image.size[0]}x{image.size[1]})", use_container_width=True)

with col_res:
    if st.button("Run analysis", type="primary", use_container_width=True):
        try:
            with st.spinner("Running model..."):
                pred = get_predictor(model_name).predict(image)
        except Exception as exc:  # show a readable error instead of a stack trace
            st.error(f"Prediction failed: {exc}")
            st.stop()

        st.subheader(f"Top class: {pred.label}")
        st.write(f"{pred.description} · model confidence **{pred.confidence:.1%}**")
        if pred.label in config.MALIGNANT_CLASSES:
            st.error("The model associates this image with a malignant class. "
                     "This is not a diagnosis: only a clinician can assess a lesion.")
        if pred.confidence < 0.5:
            st.info("Low confidence: the model is uncertain between several classes.")

        probs = (pd.DataFrame({"class": list(pred.probabilities), "probability": list(pred.probabilities.values())})
                 .sort_values("probability", ascending=False))
        st.bar_chart(probs, x="class", y="probability", horizontal=True)
        st.dataframe(probs.assign(probability=probs["probability"].map("{:.2%}".format)),
                     hide_index=True, use_container_width=True)

st.divider()
st.caption(DISCLAIMER)
