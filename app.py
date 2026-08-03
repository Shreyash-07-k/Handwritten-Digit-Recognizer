st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="🧠",
    layout="wide"
)

import streamlit as st
import numpy as np
import cv2
from PIL import Image
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas



# Load Model
model = load_model("model/digit_model.keras")

st.set_page_config(page_title="Digit Recognizer", layout="centered")

st.title("🧠 Handwritten Digit Recognizer")

st.write("Draw a digit or upload an image.")

tab1, tab2 = st.tabs(["✏ Draw Digit", "📤 Upload Image"])

# ---------------- DRAW TAB ----------------

with tab1:

    canvas_result = st_canvas(
        fill_color="black",
        stroke_width=15,
        stroke_color="white",
        background_color="black",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
    )

    if st.button("Predict Drawing"):

        if canvas_result.image_data is not None:

            img = canvas_result.image_data.astype("uint8")

            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)

            img = cv2.resize(img, (28,28))

            img = img.astype("float32")/255.0

            img = img.reshape(1,28,28,1)

            prediction = model.predict(img)

            digit = np.argmax(prediction)

            confidence = np.max(prediction)*100

            st.success(f"Predicted Digit : {digit}")

st.progress(float(confidence / 100))

st.metric("Confidence", f"{confidence:.2f}%")

# ---------------- UPLOAD TAB ----------------

with tab2:

    uploaded = st.file_uploader(
        "Upload Image",
        type=["png","jpg","jpeg"]
    )

    if uploaded is not None:

        image = Image.open(uploaded)

        st.image(image,width=250)

        img = np.array(image.convert("L"))

        _,img = cv2.threshold(
            img,
            0,
            255,
            cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU
        )

        img = cv2.resize(img,(28,28))

        img = img.astype("float32")/255.0

        img = img.reshape(1,28,28,1)

        prediction = model.predict(img)

        digit = np.argmax(prediction)

        confidence = np.max(prediction)*100

        st.success(f"Prediction : {digit}")

        st.info(f"Confidence : {confidence:.2f}%")