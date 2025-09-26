import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from pathlib import Path

# Paths
DATA_DIR = Path("data")
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 5
LR = 0.001

# Device (MPS for Apple Silicon, otherwise CPU/GPU)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def main():
    print("🚀 Starting training on device:", DEVICE)

    # Data transforms
    transform = {
        "train": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ]),
    }

    # Load datasets
    print("📂 Loading datasets...")
    train_data = datasets.ImageFolder(TRAIN_DIR, transform=transform["train"])
    val_data = datasets.ImageFolder(VAL_DIR, transform=transform["val"])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    print(f"✅ Found {len(train_data)} training images and {len(val_data)} validation images")
    print(f"✅ Number of classes: {len(train_data.classes)}")

    # Load pretrained ResNet18
    print("🔧 Loading pretrained ResNet18...")
    model = models.resnet18(pretrained=True)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(train_data.classes))
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Training loop
    for epoch in range(EPOCHS):
        print(f"\n📖 Epoch {epoch+1}/{EPOCHS}")
        model.train()
        train_loss = 0

        for batch_idx, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if batch_idx % 50 == 0:
                print(f"   🌀 Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")

        avg_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = 100 * correct / total
        print(f"✅ Epoch {epoch+1} completed | Train Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # Save model
    torch.save(model.state_dict(), MODEL_DIR / "food_model.pth")
    print("\n🎉 Training finished! Model saved to models/food_model.pth")

if __name__ == "__main__":
    main()

