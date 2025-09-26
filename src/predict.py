import torch
from torchvision import models, transforms
from PIL import Image
from pathlib import Path
import sys

MODEL_PATH = Path("models/food_model.pth")
DATA_DIR = Path("data/train")  # to get class names
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Image transforms (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_model():
    # Get class names from training data
    classes = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])

    # Load ResNet18 and modify final layer
    model = models.resnet18(pretrained=False)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, len(classes))

    # Load weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model, classes

def predict(image_path):
    model, classes = load_model()
    img = Image.open(image_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
    
    return classes[predicted.item()]

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    result = predict(image_path)
    print(f"🍽 Predicted food: {result}")

