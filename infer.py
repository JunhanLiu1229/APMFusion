from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from apmfusion.model import APMFusion

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class PairedImageDataset(Dataset):
    """Read visible/infrared pairs without requiring labels."""

    def __init__(
        self,
        root: str | Path,
        visible_dir: str = "Visible",
        infrared_dir: str = "Infrared",
        image_ext: str = ".png",
        split_file: str | None = None,
    ) -> None:
        self.root = Path(root)
        self.visible_root = self.root / visible_dir
        self.infrared_root = self.root / infrared_dir
        self.image_ext = image_ext

        if split_file:
            split_path = self.root / split_file
            if not split_path.is_file():
                raise FileNotFoundError(f"Split file not found: {split_path}")
            self.names = [line.strip().split()[0] for line in split_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        else:
            if not self.visible_root.is_dir():
                raise FileNotFoundError(f"Visible folder not found: {self.visible_root}")
            if not self.infrared_root.is_dir():
                raise FileNotFoundError(f"Infrared folder not found: {self.infrared_root}")
            suffix = self.image_ext.lower()
            vis = {
                p.stem: p.name for p in self.visible_root.iterdir()
                if p.is_file() and p.suffix.lower() == suffix
            }
            ir = {
                p.stem for p in self.infrared_root.iterdir()
                if p.is_file() and p.suffix.lower() == suffix
            }
            self.names = [vis[stem] for stem in sorted(vis.keys() & ir)]

        if not self.names:
            raise ValueError("No paired images were found. Check the split file and folder contents.")

    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        name = self.names[index]
        filename = Path(name).name
        if not Path(filename).suffix:
            filename += self.image_ext
        stem = Path(filename).stem
        extension = Path(filename).suffix
        visible_path = self.visible_root / filename
        infrared_path = self.infrared_root / f"{stem}{extension}"
        visible = self._read_rgb(visible_path)

        infrared = cv2.imread(str(infrared_path), cv2.IMREAD_GRAYSCALE)
        if infrared is None:
            raise FileNotFoundError(f"Could not read image: {infrared_path}")
        infrared = np.repeat(infrared[..., None], 3, axis=2).astype(np.float32) / 255.0

        if visible.shape[:2] != infrared.shape[:2]:
            raise ValueError(f"Visible/infrared image sizes differ for pair: {filename}")
        return {
            "visible": torch.from_numpy(visible.transpose(2, 0, 1).copy()),
            "infrared": torch.from_numpy(infrared.transpose(2, 0, 1).copy()),
            "name": filename,
        }


def load_checkpoint(path: Path) -> tuple[dict, int]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        state = checkpoint["model"]
        num_classes = int(checkpoint.get("num_classes", 15))
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        state = checkpoint["state_dict"]
        num_classes = int(checkpoint.get("num_classes", 15))
    elif isinstance(checkpoint, dict):
        state = checkpoint
        num_classes = 15
    else:
        raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)}")

    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state, num_classes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fused images with a trained APMFusion checkpoint.")
    parser.add_argument("--dataset-root", required=True, help="Folder containing Visible/ and Infrared/.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint saved by train.py.")
    parser.add_argument("--output-dir", default="./fusion_results")
    parser.add_argument("--split-file", default=None, help="Optional image list relative to dataset-root.")
    parser.add_argument("--visible-dir", default="Visible")
    parser.add_argument("--infrared-dir", default="Infrared")
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")

    checkpoint_path = Path(args.checkpoint).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state, num_classes = load_checkpoint(checkpoint_path)
    model = APMFusion(num_classes=num_classes)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    dataset = PairedImageDataset(
        root=args.dataset_root,
        visible_dir=args.visible_dir,
        infrared_dir=args.infrared_dir,
        image_ext=args.image_ext,
        split_file=args.split_file,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=(device.type == "cuda"),
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = tqdm(loader, desc="Fusing", unit="image") if tqdm is not None else loader
    with torch.inference_mode():
        for batch in iterator:
            visible = batch["visible"].to(device, non_blocking=True)
            infrared = batch["infrared"].to(device, non_blocking=True)
            fused = model(visible, infrared)["fused"][0].clamp(0, 1)
            image = (fused.cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            Image.fromarray(image, mode="RGB").save(output_dir / batch["name"][0])

    print(f"Saved {len(dataset)} fused images to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
