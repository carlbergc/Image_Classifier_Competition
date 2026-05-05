import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import AutoModel

# config ----------------------------------
TRAIN_DIR   = os.path.expanduser("~/image_classifier/dataset/osu-ai-club-image-classification/data/train")
TEST_DIR    = os.path.expanduser("~/image_classifier/dataset/osu-ai-club-image-classification/data/test")
SAVE_PATH   = os.path.expanduser("~/image_classifier/best_model_dino.pth")

CLASSES      = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
NUM_CLASSES  = len(CLASSES)
IMG_SIZE     = 280
BATCH_SIZE   = 32
EPOCHS       = 15
LR           = 1e-4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# dataset ----------------------------------
class SceneDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels     = labels
        self.transform  = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.file_paths[idx]).convert("RGB"))
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label


def load_dataset(root_dir):
    paths, labels = [], []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(root_dir, cls_name)
        if not os.path.exists(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(cls_idx)
    return paths, labels


# augmentations ----------------------------------
train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.4),
    A.HueSaturationValue(p=0.3),
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
    A.GridDistortion(p=0.3),
    A.ElasticTransform(p=0.2),
    A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# load data ----------------------------------
all_paths, all_labels = load_dataset(TRAIN_DIR)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels, test_size=0.15, stratify=all_labels, random_state=42
)

train_dataset = SceneDataset(all_paths, all_labels, transform=train_transform)
val_dataset   = SceneDataset(val_paths,   val_labels,   transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

print(f"Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")

# model ----------------------------------
class DINOv2Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Load DINOv2 base backbone from HuggingFace
        self.backbone = AutoModel.from_pretrained("facebook/dinov2-base")

        # Freeze all backbone weights - we only train the classifier head
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze the last 2 transformer blocks for light fine-tuning
        for param in self.backbone.encoder.layer[-2:].parameters():
            param.requires_grad = True

        # Classification head on top of DINOv2 features
        self.classifier = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Get the CLS token output from DINOv2 (global image representation)
        outputs = self.backbone(x)
        cls_token = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_token)


model = DINOv2Classifier(num_classes=NUM_CLASSES).to(DEVICE)

# loss, optiumizer, scheduler ----------------------------------
# Class weights to help with glacier/mountain confusion
weights   = torch.tensor([1.0, 1.0, 1.5, 1.5, 1.0, 1.0]).to(DEVICE)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=weights)

# Only optimize parameters that require gradients
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# training loop ----------------------------------
best_val_acc = 0.0
train_losses, val_losses, val_accs = [], [], []

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    running_loss = 0.0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # validate ----------------------------------
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_acc = 100.0 * correct / total
    val_losses.append(avg_val_loss)
    val_accs.append(val_acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"  ✓ New best model saved ({val_acc:.2f}%)")

    scheduler.step()

print(f"\nTraining complete. Best Val Accuracy: {best_val_acc:.2f}%")

# plot training curves ----------------------------------
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses,   label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title("Loss Curve")

plt.subplot(1, 2, 2)
plt.plot(val_accs, label="Val Accuracy", color="green")
plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.legend(); plt.title("Validation Accuracy")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/image_classifier/training_curves_dino.png"))
print("Training curves saved.")

# confusion matrix ----------------------------------
model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
model.eval()
all_preds, all_true = [], []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_true.extend(labels.numpy())

cm = confusion_matrix(all_true, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.expanduser("~/image_classifier/confusion_matrix_dino.png"))
print("Confusion matrix saved.")

print("\nClassification Report:")
print(classification_report(all_true, all_preds, target_names=CLASSES))

