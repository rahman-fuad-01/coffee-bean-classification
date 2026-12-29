import time
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --- Page Config ---
st.set_page_config(page_title="Coffee Bean Quality Classifier", page_icon="☕", layout="centered")

st.title("☕ Coffee Bean Type & Quality Classifier")
st.write("Upload an image of a coffee bean to classify it into **Defect**, **Longberry**, **Peaberry**, or **Premium** using our trained **MobileNetV2** deep learning model.")

# --- Setup Classes & Model ---
CLASS_NAMES = ['defect', 'longberry', 'peaberry', 'premium']
DEVICE = torch.device("cpu")  # Streamlit Cloud runs on CPU

@st.cache_resource
def load_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
    model.load_state_dict(torch.load("mobilenet_v2.pt", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# --- Image Preprocessing ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- File Uploader ---
uploaded_file = st.file_uploader("Choose a coffee bean image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify Bean"):
        with st.spinner("Analyzing..."):
            input_tensor = transform(image).unsqueeze(0).to(DEVICE)

            # Measure inference time
            start_time = time.time()
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                confidence, predicted_idx = torch.max(probabilities, 0)
            end_time = time.time()

            inference_time_ms = (end_time - start_time) * 1000
            pred_label = CLASS_NAMES[predicted_idx.item()].upper()
            conf_score = confidence.item() * 100

        # --- Display Results ---
        st.success(f"### Prediction: **{pred_label}**")
        col1, col2 = st.columns(2)
        col1.metric("Confidence Score", f"{conf_score:.2f}%")
        col2.metric("Inference Time", f"{inference_time_ms:.2f} ms")

        # Probability bar chart for all classes
        st.subheader("Class Probabilities")
        prob_dict = {CLASS_NAMES[i].capitalize(): float(probabilities[i].item()) for i in range(len(CLASS_NAMES))}
        st.bar_chart(prob_dict)