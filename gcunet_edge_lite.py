import os
import math
import random
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =========================================================
# CONFIG
# =========================================================
SEED = 42
IMG_SIZE = 128
TRAIN_SAMPLES = 240
VAL_SAMPLES = 60
BATCH_SIZE = 8
EPOCHS = 8
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# =========================================================
# SYNTHETIC MEDICAL STYLE DATASET
# =========================================================
def make_ellipse_mask(h, w, cx, cy, rx, ry, angle_deg):
    yy, xx = np.mgrid[0:h, 0:w]
    angle = np.deg2rad(angle_deg)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    x_shift = xx - cx
    y_shift = yy - cy

    xr = x_shift * cos_a + y_shift * sin_a
    yr = -x_shift * sin_a + y_shift * cos_a

    mask = (xr ** 2) / (rx ** 2 + 1e-8) + (yr ** 2) / (ry ** 2 + 1e-8) <= 1.0
    return mask.astype(np.float32)


def build_edge_from_mask(mask):
    mask_t = torch.tensor(mask).float().unsqueeze(0).unsqueeze(0)
    dilated = F.max_pool2d(mask_t, kernel_size=3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask_t, kernel_size=3, stride=1, padding=1)
    edge = (dilated - eroded).clamp(0, 1)
    return edge.squeeze().numpy().astype(np.float32)


def generate_synthetic_sample(img_size=IMG_SIZE):
    h = w = img_size
    image = np.random.normal(0.12, 0.03, size=(h, w)).astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)

    num_structures = random.randint(1, 3)

    for _ in range(num_structures):
        cx = random.randint(w // 4, 3 * w // 4)
        cy = random.randint(h // 4, 3 * h // 4)
        rx = random.randint(10, 28)
        ry = random.randint(8, 24)
        angle = random.randint(0, 180)

        organ = make_ellipse_mask(h, w, cx, cy, rx, ry, angle)
        intensity = random.uniform(0.45, 0.9)

        image += organ * intensity
        mask = np.maximum(mask, organ)

        if random.random() < 0.55:
            small_cx = int(np.clip(cx + random.randint(-12, 12), 8, w - 8))
            small_cy = int(np.clip(cy + random.randint(-12, 12), 8, h - 8))
            small_rx = random.randint(4, 9)
            small_ry = random.randint(4, 8)
            small_angle = random.randint(0, 180)

            small_part = make_ellipse_mask(h, w, small_cx, small_cy, small_rx, small_ry, small_angle)
            image += small_part * random.uniform(0.35, 0.65)
            mask = np.maximum(mask, small_part)

    image += np.random.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
    image = np.clip(image, 0.0, 1.0)

    edge = build_edge_from_mask(mask)

    return image.astype(np.float32), mask.astype(np.float32), edge.astype(np.float32)


class SyntheticMedSegDataset(Dataset):
    def __init__(self, num_samples):
        self.images = []
        self.masks = []
        self.edges = []

        for _ in range(num_samples):
            img, mask, edge = generate_synthetic_sample()
            self.images.append(img)
            self.masks.append(mask)
            self.edges.append(edge)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = torch.tensor(self.images[idx]).unsqueeze(0)
        mask = torch.tensor(self.masks[idx]).unsqueeze(0)
        edge = torch.tensor(self.edges[idx]).unsqueeze(0)
        return img, mask, edge


# =========================================================
# MODEL
# =========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class GlobalContextBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.query = nn.Conv2d(channels, 1, kernel_size=1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        attn = self.query(x).view(b, 1, -1)
        attn = torch.softmax(attn, dim=-1)
        x_flat = x.view(b, c, -1)
        context = torch.bmm(x_flat, attn.transpose(1, 2)).view(b, c, 1, 1)
        gate = self.transform(context)
        return x * gate + x


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_ch, out_ch)
        self.gc = GlobalContextBlock(out_ch)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        x = self.gc(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)
        self.gc = GlobalContextBlock(out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.gc(x)
        return x


class GCUNetEdgeLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(1, 32)
        self.enc2 = DownBlock(32, 64)
        self.enc3 = DownBlock(64, 128)
        self.bottleneck = DownBlock(128, 256)

        self.dec3 = UpBlock(256, 128, 128)
        self.dec2 = UpBlock(128, 64, 64)
        self.dec1 = UpBlock(64, 32, 32)

        self.mask_head = nn.Conv2d(32, 1, kernel_size=1)
        self.edge_head = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        mask_logits = self.mask_head(d1)
        edge_logits = self.edge_head(d1)
        return mask_logits, edge_logits


# =========================================================
# LOSSES AND METRICS
# =========================================================
def dice_loss(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    num = 2 * (probs * targets).sum(dim=(1, 2, 3))
    den = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps
    dice = num / den
    return 1 - dice.mean()


def dice_score_from_logits(logits, targets, eps=1e-6):
    preds = (torch.sigmoid(logits) > 0.5).float()
    num = 2 * (preds * targets).sum(dim=(1, 2, 3))
    den = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + eps
    return (num / den).mean().item()


def iou_score_from_logits(logits, targets, eps=1e-6):
    preds = (torch.sigmoid(logits) > 0.5).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - inter + eps
    return (inter / union).mean().item()


# =========================================================
# TRAIN AND VALIDATE
# =========================================================
def train_one_epoch(model, loader, optimizer, bce_loss):
    model.train()
    total_loss = 0.0

    for imgs, masks, edges in loader:
        imgs = imgs.to(DEVICE)
        masks = masks.to(DEVICE)
        edges = edges.to(DEVICE)

        optimizer.zero_grad()

        mask_logits, edge_logits = model(imgs)

        seg_loss = 0.6 * bce_loss(mask_logits, masks) + 0.4 * dice_loss(mask_logits, masks)
        edge_loss = 0.7 * bce_loss(edge_logits, edges) + 0.3 * dice_loss(edge_logits, edges)
        loss = seg_loss + 0.35 * edge_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, bce_loss):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    total_edge_dice = 0.0

    for imgs, masks, edges in loader:
        imgs = imgs.to(DEVICE)
        masks = masks.to(DEVICE)
        edges = edges.to(DEVICE)

        mask_logits, edge_logits = model(imgs)

        seg_loss = 0.6 * bce_loss(mask_logits, masks) + 0.4 * dice_loss(mask_logits, masks)
        edge_loss = 0.7 * bce_loss(edge_logits, edges) + 0.3 * dice_loss(edge_logits, edges)
        loss = seg_loss + 0.35 * edge_loss

        total_loss += loss.item()
        total_dice += dice_score_from_logits(mask_logits, masks)
        total_iou += iou_score_from_logits(mask_logits, masks)
        total_edge_dice += dice_score_from_logits(edge_logits, edges)

    n = max(len(loader), 1)
    return {
        "loss": total_loss / n,
        "dice": total_dice / n,
        "iou": total_iou / n,
        "edge_dice": total_edge_dice / n,
    }


# =========================================================
# VISUALIZATION
# =========================================================
@torch.no_grad()
def save_prediction_grid(model, dataset, path, num_examples=4):
    model.eval()
    fig, axes = plt.subplots(num_examples, 4, figsize=(12, 3 * num_examples))

    for i in range(num_examples):
        img, mask, edge = dataset[i]
        img_t = img.unsqueeze(0).to(DEVICE)

        mask_logits, edge_logits = model(img_t)
        pred_mask = (torch.sigmoid(mask_logits).cpu().squeeze().numpy() > 0.5).astype(np.float32)
        pred_edge = (torch.sigmoid(edge_logits).cpu().squeeze().numpy() > 0.5).astype(np.float32)

        axes[i, 0].imshow(img.squeeze().numpy(), cmap="gray")
        axes[i, 0].set_title("Input Image")
        axes[i, 1].imshow(mask.squeeze().numpy(), cmap="gray")
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 2].imshow(pred_mask, cmap="gray")
        axes[i, 2].set_title("Predicted Mask")
        axes[i, 3].imshow(pred_edge, cmap="hot")
        axes[i, 3].set_title("Predicted Boundary")

        for j in range(4):
            axes[i, j].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_training_curves(history, path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(epochs, history["val_dice"], label="Val Dice")
    plt.title("Dice Score")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(epochs, history["val_iou"], label="Val IoU")
    plt.title("IoU Score")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(epochs, history["val_edge_dice"], label="Val Boundary Dice")
    plt.title("Boundary Dice")
    plt.xlabel("Epoch")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


# =========================================================
# MAIN
# =========================================================
def main():
    print(f"Using device: {DEVICE}")

    train_ds = SyntheticMedSegDataset(TRAIN_SAMPLES)
    val_ds = SyntheticMedSegDataset(VAL_SAMPLES)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = GCUNetEdgeLite().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    bce_loss = nn.BCEWithLogitsLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
        "val_edge_dice": [],
    }

    best_dice = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, bce_loss)
        val_metrics = validate(model, val_loader, bce_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_iou"].append(val_metrics["iou"])
        history["val_edge_dice"].append(val_metrics["edge_dice"])

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Dice: {val_metrics['dice']:.4f} | "
            f"Val IoU: {val_metrics['iou']:.4f} | "
            f"Val Boundary Dice: {val_metrics['edge_dice']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(model.state_dict(), os.path.join(RESULTS_DIR, "best_gcunet_edge_lite.pth"))

    save_training_curves(history, os.path.join(RESULTS_DIR, "training_curves.png"))
    save_prediction_grid(model, val_ds, os.path.join(RESULTS_DIR, "prediction_examples.png"), num_examples=4)

    print("\nSaved files:")
    print("results/best_gcunet_edge_lite.pth")
    print("results/training_curves.png")
    print("results/prediction_examples.png")
    print(f"\nBest validation Dice: {best_dice:.4f}")
    print("\nPrototype completed successfully.")


if __name__ == "__main__":
    main()