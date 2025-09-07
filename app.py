import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# -----------------------------
# Load trained model
# -----------------------------
def load_trained_model():
    model = load_model("mnist_model.keras")
    return model

model = load_trained_model()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🖊️ Handwritten Digit Recognition (MNIST)")
st.write("Upload a handwritten digit image (jpg/png), and the model will predict the number.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Show uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=150)

    # Convert to numpy array
    img_array = np.array(image)

    # Preprocess: grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Resize to 28x28 (like MNIST dataset)
    resized = cv2.resize(gray, (28, 28))

    # Normalize
    normalized = resized / 255.0

    # Reshape for model [1, 28, 28]
    reshaped = np.reshape(normalized, (1, 28, 28))

    # Prediction
    prediction = model.predict(reshaped)
    pred_label = np.argmax(prediction)

    # Output
    st.subheader(f"🎯 Predicted Digit: {pred_label}")
    st.bar_chart(prediction[0])