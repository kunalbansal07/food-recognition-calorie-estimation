import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models
import json

# Load labels (Food-101 classes)
with open("src/classes.json", "r") as f:
    idx_to_class = json.load(f)

# Define preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load model
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(idx_to_class))
    model.load_state_dict(torch.load("models/food_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

# Streamlit UI
st.title("🍽 Food Recognition & Calorie Estimation")

uploaded_file = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img_tensor = transform(image).unsqueeze(0)

    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = outputs.max(1)
        pred_class = idx_to_class[str(pred.item())]

    # Calories (sample lookup)
    calories = {
        "pizza": 266,
        "burger": 295,
        "french_fries": 312,
        "ice_cream": 207
    }  # ✅ dictionary properly closed

    kcal = calories.get(pred_class.lower(), "N/A")

    st.markdown(f"### 🍴 Predicted Food: **{pred_class}**")
    if kcal != "N/A":
        st.markdown(f"🔥 Estimated Calories: **~{kcal} kcal / 100g**")
    else:
        st.markdown("⚠️ Calories info not available for this item.")

