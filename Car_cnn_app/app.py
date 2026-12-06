import os

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


CLASSES = ["no damage", "minor", "moderate", "severe"]
IMG_SIZE = (224, 224)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILES = {
    "Fine-tuned MobileNetV2": os.path.join(BASE_DIR, "finetune_color_fold0.keras"),
    "CNN from scratch": os.path.join(BASE_DIR, "scratch_cnn_fold0.keras"),
}
LOW_CONFIDENCE = 0.50


NEXT_STEP = {
    "no damage": "No damage found. Ask the customer for a clearer photo of the damaged area.",
    "minor": "Minor damage. Fast-track to a low-priority review.",
    "moderate": "Moderate damage. Send to a claims adjuster for a standard review.",
    "severe": "Severe damage. Send to a senior adjuster for a priority review.",
}

st.set_page_config(page_title="Car damage severity", page_icon="🚗")

# big title at the top, smaller subtitle, footer at the bottom right
st.markdown("""
<style>
.top {text-align: center; font-size: 3rem; font-weight: 700; letter-spacing: 3px;
      text-transform: uppercase; color: #4cc9f0; border-bottom: 1px solid #4cc9f0;
      padding-bottom: 8px;}
h1 {font-size: 1.8rem !important; text-align: center;}
.footer {position: fixed; right: 20px; bottom: 10px; color: gray; z-index: 100;}
</style>
<div class="top">CNN Project</div>
<div class="footer">By Piyush Tak</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)


def prepare(img, model_name):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(IMG_SIZE, Image.NEAREST)
    x = np.asarray(img, dtype="float32")[np.newaxis, ...]
    if model_name == "CNN from scratch":
        return x / 255.0
    return preprocess_input(x)


def next_step(label, confidence):
    if confidence < LOW_CONFIDENCE:
        return "The model is not sure about this photo. Send it to a person to review."
    return NEXT_STEP[label]


# --- Sidebar ---
with st.sidebar:
    st.header("About this project")
    st.write("Two models sort car photos into four groups: no damage, minor, moderate and severe.")
    st.write(
        "Fine-tuned MobileNetV2: on 324 photos it had never seen, it was exactly right "
        "67% of the time and right or one level off 96% of the time."
    )

# --- Main page ---
st.title("Car damage severity")
st.write("Choose a model and upload a photo of a car.")

model_name = st.radio("Choose a model", list(MODEL_FILES))
model_file = MODEL_FILES[model_name]

if not os.path.exists(model_file):
    st.error(f"The model file {model_file} was not found.")
    st.stop()

uploaded = st.file_uploader("Choose a car photo", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload a JPG or PNG photo to see a prediction.")
else:
    photo = Image.open(uploaded)

    with st.spinner("Checking the photo..."):
        probs = load_model(model_file).predict(prepare(photo, model_name), verbose=0)[0]

    label = CLASSES[int(np.argmax(probs))]
    confidence = float(np.max(probs))

    left, right = st.columns(2)
    left.image(photo, caption="Your photo", width=350)
    with right:
        st.metric("Prediction", label.title())
        st.metric("Confidence", f"{confidence:.0%}")
        st.info(next_step(label, confidence))

    st.subheader("How likely each group is")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES), color="#4cc9f0")
