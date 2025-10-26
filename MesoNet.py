"""
MesoNet PyTorch implementation (Meso-4 style)
For Suspicious Activity Detection dataset:
  Classes = Normal, Peaking, Sneaking, Stealing

Now enhanced with YOLOv8-based human focus cropping.
This focuses on the person region before feeding into the classifier.

Usage examples:
  # Train (Train folder will be split 80/20 into train/val)
  python MesoNet.py --data ./Mesonet/Train --epochs 30 --batch-size 32

  # Evaluate on Test folder after training
  python MesoNet.py --data ./Mesonet/Test --evaluate --checkpoint ./checkpoints/mesonet_best.pth
"""

import argparse
import os
from pathlib import Path
from PIL import Image
import cv2

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Dataset
from torchvision import transforms, datasets

# YOLOv8 person detector
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")

# ---------------------- MODEL ----------------------
class MesoNet(nn.Module):
    def __init__(self, num_classes=4, in_channels=3):
        super().__init__()

        def conv_block(in_ch, out_ch, k=3, p=1):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=k, padding=p),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )

        self.block1 = conv_block(in_channels, 8)
        self.block2 = conv_block(8, 16)
        self.block3 = conv_block(16, 32)
        self.block4 = conv_block(32, 64)

        self.adaptpool = nn.AdaptiveAvgPool2d((3, 3))

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.adaptpool(x)
        x = self.fc(x)
        return x


# ---------------------- TRANSFORMS ----------------------
def make_transforms(img_size=224, train=True):
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])


# ---------------------- CUSTOM DATASET ----------------------
class HumanFocusDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.dataset = datasets.ImageFolder(root_dir)
        self.transform = transform
        self.detector = YOLO("yolov8n.pt")  # lightweight pretrained model

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_path, label = self.dataset.imgs[idx]
        img = cv2.imread(img_path)

        if img is None:
            raise FileNotFoundError(f"Unable to read image: {img_path}")

        # Run person detection
        results = self.detector.predict(img, verbose=False)
        persons = [b.xyxy[0].cpu().numpy().astype(int)
                   for b in results[0].boxes if int(b.cls[0]) == 0]

        # Crop to first detected person
        if len(persons):
            x1, y1, x2, y2 = persons[0]
            img = img[y1:y2, x1:x2]
        else:
            # fallback: center crop if no person found
            h, w = img.shape[:2]
            s = min(h, w)
            y1 = (h - s) // 2
            x1 = (w - s) // 2
            img = img[y1:y1 + s, x1:x1 + s]

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


# ---------------------- LOADERS ----------------------
def get_loaders(data_dir, batch_size=32, img_size=224, num_workers=4, split_train=True):
    base_dataset = HumanFocusDataset(data_dir, transform=make_transforms(img_size, train=True))
    classes = base_dataset.dataset.classes

    if split_train:
        n_total = len(base_dataset)
        n_val = int(0.2 * n_total)
        n_train = n_total - n_val
        train_ds, val_ds = random_split(base_dataset, [n_train, n_val])

        # override transforms separately
        train_ds.dataset.transform = make_transforms(img_size, train=True)
        val_ds.dataset.transform = make_transforms(img_size, train=False)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return train_loader, val_loader, classes
    else:
        loader = DataLoader(base_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        return loader, None, classes


# ---------------------- TRAIN / EVAL ----------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total


# ---------------------- UTILS ----------------------
def save_checkpoint(state, checkpoint_dir, name='mesonet_ckpt.pth'):
    os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(state, os.path.join(checkpoint_dir, name))


def parse_args():
    p = argparse.ArgumentParser(description='Train/Evaluate MesoNet for Suspicious Activity Detection (Human-Focused)')
    p.add_argument('--data', required=True, help='Path to dataset root (must contain class folders)')
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--img-size', type=int, default=224)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--checkpoint-dir', type=str, default='./checkpoints')
    p.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint for evaluation')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--evaluate', action='store_true', help='Only run evaluation on dataset')
    return p.parse_args()


# ---------------------- MAIN ----------------------
def main():
    args = parse_args()
    device = torch.device(args.device)

    if args.evaluate:
        loader, _, classes = get_loaders(args.data, batch_size=args.batch_size,
                                         img_size=args.img_size, num_workers=args.workers, split_train=False)
        model = MesoNet(num_classes=len(classes)).to(device)
        criterion = nn.CrossEntropyLoss()
        if args.checkpoint is None:
            raise ValueError("--checkpoint must be provided in evaluation mode")
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        loss, acc = evaluate(model, loader, criterion, device)
        print(f"Evaluation on {args.data} | Loss {loss:.4f} | Accuracy {acc:.4f}")
        return

    # Training mode
    train_loader, val_loader, classes = get_loaders(args.data, batch_size=args.batch_size,
                                                    img_size=args.img_size, num_workers=args.workers, split_train=True)

    model = MesoNet(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss {train_loss:.4f} Acc {train_acc:.4f} | Val Loss {val_loss:.4f} Acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({'epoch': epoch,
                             'model_state': model.state_dict(),
                             'optimizer_state': optimizer.state_dict(),
                             'classes': classes},
                            args.checkpoint_dir, name='mesonet_best.pth')

    print(f"Training finished. Best val acc: {best_val_acc:.4f}")


if __name__ == '__main__':
    main()
