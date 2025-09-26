import os
import shutil
import random
from pathlib import Path

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")

def prepare_data():
    images_dir = RAW_DIR / "images"
    meta_dir = RAW_DIR / "meta"

    # Make sure output dirs exist
    for d in [TRAIN_DIR, VAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    train_txt = meta_dir / "train.txt"
    test_txt = meta_dir / "test.txt"

    if train_txt.exists() and test_txt.exists():
        print("Using meta files for split...")
        with open(train_txt) as f:
            train_files = [line.strip() + ".jpg" for line in f]
        with open(test_txt) as f:
            val_files = [line.strip() + ".jpg" for line in f]
    else:
        print("No meta files found → doing random split...")
        all_files = [p for p in images_dir.glob("*/*.jpg")]
        random.shuffle(all_files)
        split_idx = int(0.8 * len(all_files))
        train_files = all_files[:split_idx]
        val_files = all_files[split_idx:]

    # Function to copy images into folders
    def copy_files(file_list, dest_dir):
        for file in file_list:
            cls = Path(file).parent.name
            cls_dir = dest_dir / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(images_dir / cls / Path(file).name, cls_dir)

    # Copy files
    copy_files(train_files, TRAIN_DIR)
    copy_files(val_files, VAL_DIR)
    print("✅ Data prepared: train/ and val/ created!")
# Save class index mapping for later use in prediction/app
from torchvision import datasets
import json

train_dataset = datasets.ImageFolder("data/train")
classes = train_dataset.classes
idx_to_class = {i: c for i, c in enumerate(classes)}

with open("src/classes.json", "w") as f:
    json.dump(idx_to_class, f)

print("✅ classes.json saved with", len(classes), "classes!")


if __name__ == "__main__":
    prepare_data()

