import os
import csv
import torch
import timm
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

# config ------------------------------------
TEST_DIR   = os.path.expanduser("~/image_classifier/dataset/osu-ai-club-image-classification/data/test")
MODEL_PATH = os.path.expanduser("~/image_classifier/best_model.pth")
OUTPUT_CSV = os.path.expanduser("~/image_classifier/submission.csv")

CLASSES     = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IDX_TO_CLASS = {idx: cls for idx, cls in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
IMG_SIZE    = 280
BATCH_SIZE  = 16
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# test dataset ------------------------------------
class TestDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir   = img_dir
        self.filenames = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.filenames[idx])
        image    = np.array(Image.open(img_path).convert("RGB"))
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, self.filenames[idx]


# transform ------------------------------------
test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# load data ------------------------------------
test_dataset = TestDataset(TEST_DIR, transform=test_transform)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

print(f"Test images found: {len(test_dataset)}")

# load model ------------------------------------
model = timm.create_model("swin_small_patch4_window7_224", pretrained=False, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model loaded successfully")

# predict section ------------------------------------
all_filenames  = []
all_predictions = []

with torch.no_grad():
    for images, filenames in test_loader:
        images  = images.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)

        for filename, pred_idx in zip(filenames, predicted):
            all_filenames.append(filename)
            all_predictions.append(IDX_TO_CLASS[pred_idx.item()])

# write csv ------------------------------------
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "class"])
    for filename, predicted_class in zip(all_filenames, all_predictions):
        writer.writerow([filename, predicted_class])

print(f"Predictions written to {OUTPUT_CSV}")
print(f"Total predictions: {len(all_predictions)}")