import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- Settings that must match training exactly -------------------------------
CLASSES = ["no damage", "minor", "moderate", "severe"]   # output index 0 to 3
IMG_SIZE = (224, 224)
MODEL_FILE = "car_damage_model.keras"
LOW_CONFIDENCE = 0.50   # below this, the photo goes to a person

# Illustrative routing for the demo, not a real claims policy
NEXT_STEP = {
    "no damage": "No damage found. Ask the customer for a clearer photo of the damaged area.",
    "minor": "Minor damage. Fast-track to a low-priority review.",
    "moderate": "Moderate damage. Send to a claims adjuster for a standard review.",
    "severe": "Severe damage. Send to a senior adjuster for a priority review.",
}

st.set_page_config(page_title="Car damage severity", page_icon="🚗")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_FILE)


def prepare(img: Image.Image) -> np.ndarray:
    """Same steps as training: RGB, 224x224, MobileNetV2 scaling."""
    img = ImageOps.exif_transpose(img).convert("RGB")   
    img = img.resize(IMG_SIZE, Image.NEAREST)           
    x = np.asarray(img, dtype="float32")[np.newaxis, ...]
    return preprocess_input(x)


def next_step(label: str, confidence: float) -> str:
    if confidence < LOW_CONFIDENCE:
        return "The model is not sure about this photo. Send it to a person to review."
    return NEXT_STEP[label]


# --- Sidebar -------------------------------------------------------------------
with st.sidebar:
    st.header("About this model")
    st.write(
        "A pretrained image model (MobileNetV2), adapted to sort car photos "
        "into four groups: no damage, minor, moderate and severe."
    )
    st.write(
        "On 324 photos it had never seen, it was exactly right 67% of the time "
        "(random guessing: 25%) and right or one level off 96% of the time."
    )
    st.write("Moderate is the hardest group: only 40% of moderate photos were identified.")
    st.warning("Demo only. Do not use it to decide real insurance claims.")

# --- Main page -----------------------------------------------------------------
st.title("Car damage severity")
st.write(
    "Upload a photo of a car. The model estimates how damaged it looks and "
    "suggests what a claims team could do next."
)

if not os.path.exists(MODEL_FILE):
    st.error(
        f"The model file {MODEL_FILE} was not found. "
        "Put it in the same folder as app.py and restart the app."
    )
    st.stop()

uploaded = st.file_uploader("Choose a car photo", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload a JPG or PNG photo to see a prediction.")
else:
    try:
        photo = Image.open(uploaded)
        photo.load()
    except Exception:
        st.error("This file could not be read as an image. Try a JPG or PNG photo.")
        st.stop()

    st.image(photo, caption="Your photo", width=420)

    with st.spinner("Checking the photo..."):
        probs = load_model().predict(prepare(photo), verbose=0)[0]

    label = CLASSES[int(np.argmax(probs))]
    confidence = float(np.max(probs))

    st.subheader(f"Prediction: {label} ({confidence:.0%})")
    st.info(next_step(label, confidence))

    st.write("How likely each group is:")
    for name, p in zip(CLASSES, probs):
        st.write(f"{name}: {p:.1%}")
        st.progress(float(p))

    st.caption(
        "The model assumes the photo shows a car. A photo of something else "
        "will still get a prediction."
    )
