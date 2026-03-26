import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load model
model = tf.keras.models.load_model("pneumonia_model.keras")

# Title
st.title("🩺 Pneumonia Detection App")
st.write("Upload a chest X-ray image")

# Upload image
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    # Display image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # 🔥 Preprocess (FIXED COMPLETELY)
    img = Image.open(uploaded_file).convert("RGB")   # force 3 channels
    img = img.resize((160, 160))
    img = np.array(img)

    # Extra safety (handles grayscale edge cases)
    if len(img.shape) == 2:
        img = np.stack((img,)*3, axis=-1)

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)[0][0]

    # Output
    st.subheader("Prediction Result:")

    if prediction > 0.5:
        st.error(f"⚠️ Pneumonia Detected")
        st.write(f"Confidence: {prediction:.2f}")
    else:
        st.success(f"✅ Normal")
        st.write(f"Confidence: {1 - prediction:.2f}")