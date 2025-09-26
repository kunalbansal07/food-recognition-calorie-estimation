import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import os

# Load model
MODEL_PATH = "models/food_model.pth"

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Load class names from training data
class_names = sorted(os.listdir("data/train"))

# Define model (ResNet18 same as training)
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Simple calorie lookup (extend as needed)
calorie_lookup = {
    "pizza": 266,
    "burger": 295,
    "sushi": 200,
    "cake": 350,
    "ice_cream": 207
}

def predict(image):
    img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img)
        _, preds =_

