from pathlib import Path

import streamlit as st
import tensorflow as tf

from utils import CLASS_NAMES, grad_cam, load_image, overlay_heatmap, predict, preprocess

MODEL_PATH = Path(__file__).parent / "model" / "pneumonia_mobilenetv2.keras"
DISCLAIMER = (
    "For education and research only. This is not a medical device or a diagnosis. "
    "A qualified doctor must interpret any X-ray."
)


@st.cache_resource          # load the model once, not on every click
def get_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


st.set_page_config(page_title="Chest X-ray pneumonia detection", layout="wide")
st.title("Chest X-ray pneumonia detection")
st.warning(DISCLAIMER)

if not MODEL_PATH.exists():
    st.error("Model file not found. Train the notebook and put "
             "pneumonia_mobilenetv2.keras in the model/ folder.")
    st.stop()

uploaded = st.file_uploader("Upload a frontal chest X-ray", type=["png", "jpg", "jpeg"])
st.caption("The app cannot tell whether an image is really a chest X-ray.")

if uploaded is None:
    st.stop()

try:
    image = load_image(uploaded)
except Exception:
    st.error("This file could not be read as an image. Try another PNG or JPEG.")
    st.stop()

model = get_model()
array = preprocess(image)
index, confidence, probability = predict(model, array)
overlay = overlay_heatmap(image, grad_cam(model, array))
label = CLASS_NAMES[index]

left, right = st.columns(2)
left.metric("Prediction", label)
right.metric("Model confidence", f"{confidence:.1%}")
left.image(image, caption="Uploaded X-ray", width="stretch")
right.image(overlay, caption=f"Grad-CAM for {label}", width="stretch")

st.info("Red areas influenced this prediction most. The map is coarse and does not "
        "show where disease is. Confidence is not a calibrated medical probability.")

report = (
    "Chest X-ray analysis summary\n"
    f"File: {uploaded.name}\n"
    f"Prediction: {label}\n"
    f"Model confidence: {confidence:.1%}\n"
    f"Pneumonia probability: {probability:.4f}\n\n"
    f"{DISCLAIMER}\n"
)
st.download_button("Download summary", report, file_name="xray_summary.txt")
