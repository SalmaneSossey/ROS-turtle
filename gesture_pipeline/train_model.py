#!/usr/bin/env python3
"""
Task 3.2 – CNN Training Script
Defines and trains a simple CNN for 4-class gesture classification,
then saves the weights to gesture_model.pth.

Usage:
    python3 train_model.py

Expected dataset layout:
    gesture_pipeline/
        dataset/
            up/       *.jpg
            down/     *.jpg
            left/     *.jpg
            right/    *.jpg
"""

import os
import time
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR  = os.path.join(SCRIPT_DIR, 'dataset')
MODEL_PATH   = os.path.join(SCRIPT_DIR, 'gesture_model.pth')

IMG_SIZE     = 64
BATCH_SIZE   = 32
NUM_EPOCHS   = 20
LEARNING_RATE = 1e-3
VAL_SPLIT    = 0.2     # 20 % of data used for validation
NUM_CLASSES  = 4       # up, down, left, right
RANDOM_SEED  = 42

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[INFO] Entraînement sur : {DEVICE}')


# ──────────────────────────────────────────────────────────────
# Model Architecture – matches gesture_control_node.py exactly
# ──────────────────────────────────────────────────────────────
class GestureCNN(nn.Module):
    """Two-block convolutional network for gesture recognition."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super(GestureCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 64 → 32

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 32 → 16

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),           # 16 → 8
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


# ──────────────────────────────────────────────────────────────
# Data transforms
# ──────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ──────────────────────────────────────────────────────────────
# Dataset loading
# ──────────────────────────────────────────────────────────────
def load_datasets():
    """Load the full dataset, split into train / val."""
    full_dataset = datasets.ImageFolder(DATASET_DIR, transform=train_transform)
    class_names  = full_dataset.classes
    print(f'[INFO] Classes détectées : {class_names}')

    n_total = len(full_dataset)
    n_val   = int(n_total * VAL_SPLIT)
    n_train = n_total - n_val
    print(f'[INFO] Total: {n_total} | Train: {n_train} | Val: {n_val}')

    torch.manual_seed(RANDOM_SEED)
    train_ds, val_ds = random_split(full_dataset, [n_train, n_val])

    # Override val transform
    val_ds.dataset = copy.deepcopy(full_dataset)
    val_ds.dataset.transform = val_transform

    return (
        DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2),
        DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2),
        class_names,
    )


# ──────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────
def train():
    train_loader, val_loader, class_names = load_datasets()

    model     = GestureCNN(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    print(f'\n{"Epoch":>6} | {"Train Loss":>10} | {"Train Acc":>9} | {"Val Loss":>8} | {"Val Acc":>7} | {"Time":>6}')
    print('-' * 62)

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()

        # ── Train ──
        model.train()
        running_loss = running_correct = total = 0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, preds   = torch.max(outputs, 1)
            running_loss    += loss.item() * images.size(0)
            running_correct += (preds == labels).sum().item()
            total           += images.size(0)

        train_loss = running_loss / total
        train_acc  = running_correct / total

        # ── Validate ──
        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss    = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss    += loss.item() * images.size(0)
                val_correct += (preds == labels).sum().item()
                val_total   += images.size(0)

        val_loss_avg = val_loss / max(val_total, 1)
        val_acc      = val_correct / max(val_total, 1)

        scheduler.step()

        elapsed = time.time() - t0
        print(f'{epoch:>6} | {train_loss:>10.4f} | {train_acc:>8.2%} | '
              f'{val_loss_avg:>8.4f} | {val_acc:>6.2%} | {elapsed:>5.1f}s')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

    print(f'\n[INFO] Meilleure précision de validation : {best_val_acc:.2%}')
    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f'[INFO] Poids sauvegardés dans : {MODEL_PATH}')

    return class_names


# ──────────────────────────────────────────────────────────────
# Confusion matrix (simple, no sklearn required)
# ──────────────────────────────────────────────────────────────
def print_summary(class_names):
    print('\n[INFO] Chargement du modèle pour évaluation finale …')
    _, val_loader, _ = load_datasets()

    model = GestureCNN(num_classes=len(class_names)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    n = len(class_names)
    confusion = [[0] * n for _ in range(n)]

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            for t, p in zip(labels.tolist(), preds.tolist()):
                confusion[t][p] += 1

    print('\nMatrice de confusion (lignes=réel, colonnes=prédit):')
    header = '        ' + '  '.join(f'{c:>6}' for c in class_names)
    print(header)
    for i, row in enumerate(confusion):
        print(f'{class_names[i]:>8}' + '  '.join(f'{v:>6}' for v in row))

    correct = sum(confusion[i][i] for i in range(n))
    total   = sum(sum(row) for row in confusion)
    print(f'\nPrécision globale sur validation : {correct}/{total} = {correct/max(total,1):.2%}')


if __name__ == '__main__':
    class_names = train()
    print_summary(class_names)
