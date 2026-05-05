import os
import csv
import torch
import torch.nn as nn
import timm
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import AutoModel

# ─── CONFIG ───────────────────────────────────────────────────────────────────
TEST_DIR       = os.path.expanduser("~/image_classifier/dataset/osu-ai-club-image-classification/data/test")
OUTPUT_CSV     = os.path.expanduser("~/image_classifier/submission_ensemble.csv")

# ── UPDATE THESE PATHS AFTER TRAINING ──
SWIN_PATH      = os.path.expanduser("~/image_classifier/best_model.pth")
DINO_PATH      = os.path.expanduser("~/image_classifier/best_model_dino.pth")

CLASSES        = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IDX_TO_CLASS   = {idx: cls for idx, cls in enumerate(CLASSES)}
NUM_CLASSES    = len(CLASSES)
IMG_SIZE       = 224
BATCH_SIZE     = 8
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ─── TEST DATASET ─────────────────────────────────────────────────────────────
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


# ─── TRANSFORM ────────────────────────────────────────────────────────────────
test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
test_dataset = TestDataset(TEST_DIR, transform=test_transform)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

print(f"Test images found: {len(test_dataset)}")

# ─── DINOV2 MODEL CLASS ───────────────────────────────────────────────────────
class DINOv2Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-base")
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.encoder.layer[-2:].parameters():
            param.requires_grad = True
        self.classifier = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        outputs   = self.backbone(x)
        cls_token = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_token)


# ─── LOAD ALL THREE MODELS ────────────────────────────────────────────────────
print("Loading Swin-Small...")
swin_model = timm.create_model("swin_small_patch4_window7_224", pretrained=False, num_classes=NUM_CLASSES)
swin_model.load_state_dict(torch.load(SWIN_PATH, map_location=DEVICE))
swin_model = swin_model.to(DEVICE)
swin_model.eval()

print("Loading DINOv2...")
dino_model = DINOv2Classifier(num_classes=NUM_CLASSES)
dino_model.load_state_dict(torch.load(DINO_PATH, map_location=DEVICE))
dino_model = dino_model.to(DEVICE)
dino_model.eval()

print("All models loaded successfully")

# ─── ENSEMBLE PREDICT WITH TTA ────────────────────────────────────────────────
all_filenames   = []
all_predictions = []

with torch.no_grad():
    for images, filenames in test_loader:
        images = images.to(DEVICE)

        # TTA - 2 augmentations per model
        def tta_predict(model, imgs):
            out1 = model(imgs)
            out2 = model(torch.flip(imgs, dims=[3]))
            return (out1 + out2) / 2

        # Get TTA predictions from all three models
        out_swin   = tta_predict(swin_model,   images)
        out_dino   = tta_predict(dino_model,   images)

        # Average all three models together
        # DINOv2 gets higher weight since it performed best
        outputs = (out_swin * 0.25 + out_dino * 0.75)

        _, predicted = outputs.max(1)

        for filename, pred_idx in zip(filenames, predicted):
            all_filenames.append(filename)
            all_predictions.append(IDX_TO_CLASS[pred_idx.item()])

# ─── WRITE CSV ────────────────────────────────────────────────────────────────
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "class"])
    for filename, predicted_class in zip(all_filenames, all_predictions):
        writer.writerow([filename, predicted_class])

print(f"Predictions written to {OUTPUT_CSV}")
print(f"Total predictions: {len(all_predictions)}")