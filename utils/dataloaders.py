import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class HRIPCBDataset(Dataset):
    """
    HRIPCB Dataset loader for YOLO detection.
    Handles loading images and corresponding YOLO format labels.
    """

    def __init__(self, img_dir, label_dir, img_size=640, augment=False, mosaic=False):
        """
        Args:
            img_dir (str): Path to images directory
            label_dir (str): Path to labels directory
            img_size (int): Target image size
            augment (bool): Enable data augmentation
            mosaic (bool): Enable Mosaic augmentation
        """
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.augment = augment
        self.mosaic = mosaic

        # Get list of image files
        self.img_files = sorted(
            [
                f
                for f in self.img_dir.glob("*")
                if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
            ]
        )

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        """
        Returns:
            image (torch.Tensor): Image tensor [C, H, W]
            labels (torch.Tensor): YOLO format labels [num_objs, 5] (cls, cx, cy, w, h)
        """
        img_path = self.img_files[idx]
        label_path = self.label_dir / img_path.stem / ".txt"

        # Load image
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        # Load labels
        labels = self._load_labels(label_path, h, w)

        # Resize image
        image = self._resize_image(image, self.img_size)

        # Apply augmentation
        if self.augment:
            image = self._apply_augmentation(image)

        # Convert to tensor
        image = torch.from_numpy(image).float() / 255.0
        image = image.permute(2, 0, 1)  # [H, W, C] -> [C, H, W]

        labels = torch.from_numpy(labels).float()

        return image, labels

    def _load_labels(self, label_path, img_h, img_w):
        """
        Load YOLO format labels.
        Format: class_id center_x center_y width height (normalized 0-1)
        """
        labels = np.zeros((0, 5), dtype=np.float32)

        if not label_path.exists():
            return labels

        with open(label_path, "r") as f:
            lines = f.readlines()

        objs = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                objs.append([float(x) for x in parts[:5]])

        return np.array(objs, dtype=np.float32)

    def _resize_image(self, image, target_size):
        """Resize image to target size with padding."""
        h, w = image.shape[:2]
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Add padding
        padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        y_start = (target_size - new_h) // 2
        x_start = (target_size - new_w) // 2
        padded[y_start : y_start + new_h, x_start : x_start + new_w] = resized

        return padded

    def _apply_augmentation(self, image):
        """Apply random augmentation to image."""
        # Random brightness
        if random.random() < 0.5:
            brightness = random.uniform(0.7, 1.3)
            image = cv2.convertScaleAbs(image, alpha=brightness, beta=0)

        # Random contrast
        if random.random() < 0.5:
            contrast = random.uniform(0.7, 1.3)
            image = cv2.convertScaleAbs(image, alpha=contrast, beta=0)

        # Random horizontal flip
        if random.random() < 0.5:
            image = cv2.flip(image, 1)

        return image

    def mosaic_augmentation(self, indices):
        """
        Mosaic augmentation: combine 4 images into one.
        """
        s = self.img_size
        yc, xc = [int(random.uniform(-x, 2 * s + x)) for x in (s // 2, s // 2)]

        mosaic_image = np.full((2 * s, 2 * s, 3), 114, dtype=np.uint8)
        mosaic_labels = []

        for i, idx in enumerate(indices):
            img_path = self.img_files[idx]
            image = cv2.imread(str(img_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            h, w = image.shape[:2]
            image = self._resize_image(image, s)

            # Determine position
            if i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, 2 * s), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(2 * s, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, 2 * s), min(2 * s, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(h, y2a - y1a)

            mosaic_image[y1a:y2a, x1a:x2a] = image[y1b:y2b, x1b:x2b]

        return mosaic_image


def create_dataloaders(data_cfg, batch_size=16, num_workers=0, augment=True):
    """
    Create train and validation dataloaders.

    Args:
        data_cfg (dict): Data configuration with keys 'train', 'val'
        batch_size (int): Batch size
        num_workers (int): Number of worker processes
        augment (bool): Enable augmentation for training

    Returns:
        train_loader, val_loader: DataLoader objects
    """
    train_dataset = HRIPCBDataset(
        img_dir=data_cfg["train_img"],
        label_dir=data_cfg["train_label"],
        augment=augment,
        mosaic=True,
    )

    val_dataset = HRIPCBDataset(
        img_dir=data_cfg["val_img"],
        label_dir=data_cfg["val_label"],
        augment=False,
        mosaic=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader
