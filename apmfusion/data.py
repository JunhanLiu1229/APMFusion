from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PairedFusionDataset(Dataset):
    """Paired visible/infrared training data with pixel labels."""

    def __init__(
        self,
        root: str | Path,
        split_file: str = "train.txt",
        visible_dir: str = "Visible",
        infrared_dir: str = "Infrared",
        label_dir: str = "Label",
        image_ext: str = ".png",
        label_ext: str = ".png",
        crop_size: int = 224,
        scales: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75),
        padded_length: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.visible_root = self.root / visible_dir
        self.infrared_root = self.root / infrared_dir
        self.label_root = self.root / label_dir
        self.image_ext = image_ext
        self.label_ext = label_ext
        self.crop_size = int(crop_size)
        self.scales = tuple(float(s) for s in scales)
        split_path = self.root / split_file
        if not split_path.is_file():
            raise FileNotFoundError(f"Training split not found: {split_path}")
        self.names = [line.strip().split()[0] for line in split_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not self.names:
            raise ValueError(f"Training split is empty: {split_path}")

        if padded_length is not None and padded_length > len(self.names):
            extra = padded_length - len(self.names)
            repeats, remainder = divmod(extra, len(self.names))
            self.names = self.names * (repeats + 1) + random.sample(self.names, remainder)

    @staticmethod
    def _filename(stem: str, extension: str) -> str:
        path = Path(stem)
        return path.name if path.suffix else path.name + extension

    def _read(self, folder: Path, stem: str, extension: str, mode: int) -> np.ndarray:
        path = folder / self._filename(stem, extension)
        image = cv2.imread(str(path), mode)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return image

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        stem = self.names[index]
        visible = self._read(self.visible_root, stem, self.image_ext, cv2.IMREAD_COLOR)
        visible = cv2.cvtColor(visible, cv2.COLOR_BGR2RGB)
        infrared = self._read(self.infrared_root, stem, self.image_ext, cv2.IMREAD_GRAYSCALE)
        infrared = np.repeat(infrared[..., None], 3, axis=2)
        label = self._read(self.label_root, stem, self.label_ext, cv2.IMREAD_GRAYSCALE)

        if random.random() < 0.5:
            visible = cv2.flip(visible, 1)
            infrared = cv2.flip(infrared, 1)
            label = cv2.flip(label, 1)

        scale = random.choice(self.scales)
        height = max(1, int(visible.shape[0] * scale))
        width = max(1, int(visible.shape[1] * scale))
        visible = cv2.resize(visible, (width, height), interpolation=cv2.INTER_LINEAR)
        infrared = cv2.resize(infrared, (width, height), interpolation=cv2.INTER_LINEAR)
        label = cv2.resize(label, (width, height), interpolation=cv2.INTER_NEAREST)

        crop = self.crop_size
        top = random.randint(0, max(0, height - crop))
        left = random.randint(0, max(0, width - crop))
        visible = visible[top:top + crop, left:left + crop]
        infrared = infrared[top:top + crop, left:left + crop]
        label = label[top:top + crop, left:left + crop]

        pad_h = crop - visible.shape[0]
        pad_w = crop - visible.shape[1]
        pad_top, pad_left = pad_h // 2, pad_w // 2
        pad_bottom, pad_right = pad_h - pad_top, pad_w - pad_left
        pads = ((pad_top, pad_bottom), (pad_left, pad_right))
        visible = np.pad(visible, (*pads, (0, 0)), mode="constant")
        infrared = np.pad(infrared, (*pads, (0, 0)), mode="constant")
        label = np.pad(label, pads, mode="constant", constant_values=255)
        valid = np.zeros((crop, crop), dtype=np.float32)
        valid[pad_top:crop - pad_bottom, pad_left:crop - pad_right] = 1.0

        visible = torch.from_numpy(visible.transpose(2, 0, 1).copy()).float().div_(255.0)
        infrared = torch.from_numpy(infrared.transpose(2, 0, 1).copy()).float().div_(255.0)
        label = torch.from_numpy(label.copy()).long()
        valid = torch.from_numpy(valid[None])
        return {"visible": visible, "infrared": infrared, "label": label, "valid": valid}
