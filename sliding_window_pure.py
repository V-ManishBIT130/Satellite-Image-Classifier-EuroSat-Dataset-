"""
sliding_window_pure.py
======================
Pure EuroSAT sliding-window inference with hard argmax only.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from tqdm import tqdm


CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]

CLASS_COLORS = {
    "AnnualCrop": (255, 210, 0),
    "Forest": (34, 139, 34),
    "HerbaceousVegetation": (144, 238, 144),
    "Highway": (128, 128, 128),
    "Industrial": (255, 140, 0),
    "Pasture": (173, 255, 47),
    "PermanentCrop": (210, 180, 140),
    "Residential": (220, 20, 60),
    "River": (30, 144, 255),
    "SeaLake": (0, 0, 139),
}


def build_transform():
    return transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_model(weights_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(2048, len(CLASS_NAMES))
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(device)
    model.eval()
    return model


def compute_starts(length, patch_size, stride):
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return starts


def sliding_window(image, image_np, model, device, patch_size, stride, batch_size):
    h, w = image_np.shape[:2]
    y_starts = compute_starts(h, patch_size, stride)
    x_starts = compute_starts(w, patch_size, stride)
    total = len(y_starts) * len(x_starts)

    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    class_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)

    tf = build_transform()
    patches = []
    positions = []

    def flush():
        if not patches:
            return
        batch_tensors = [tf(crop) for crop in patches]
        batch = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            logits = model(batch)
            preds = F.softmax(logits, dim=1).argmax(dim=1).cpu().numpy()

        for (xp, yp), pred in zip(positions, preds):
            color = np.array(CLASS_COLORS[CLASS_NAMES[int(pred)]], dtype=np.uint8)
            overlay[yp:yp + patch_size, xp:xp + patch_size] = color
            class_counts[int(pred)] += 1

        patches.clear()
        positions.clear()

    pbar = tqdm(total=total, desc="Inference")
    for y in y_starts:
        for x in x_starts:
            patches.append(image.crop((x, y, x + patch_size, y + patch_size)))
            positions.append((x, y))
            if len(patches) >= batch_size:
                flush()
                pbar.update(batch_size)
    flush()
    pbar.n = total
    pbar.refresh()
    pbar.close()

    return overlay, class_counts, total


def build_text_bar(width, text):
    bar_height = max(32, int(width * 0.04))
    bar = Image.new("RGB", (width, bar_height), color=(245, 245, 245))
    draw = ImageDraw.Draw(bar)
    draw.text((10, max(0, (bar_height - 12) // 2)), text, fill=(0, 0, 0))
    return bar


def main():
    parser = argparse.ArgumentParser(description="Pure EuroSAT sliding-window inference.")
    parser.add_argument("image_path", type=str)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return

    weights_path = Path("eurosat_resnet50_pure_best.pth")
    if not weights_path.exists():
        print("Error: eurosat_resnet50_pure_best.pth not found.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image, dtype=np.uint8)
    model = load_model(weights_path, device)

    overlay, counts, total = sliding_window(
        image,
        image_np,
        model,
        device,
        args.patch_size,
        args.stride,
        args.batch_size,
    )

    blended = ((args.alpha * overlay) + ((1.0 - args.alpha) * image_np)).clip(0, 255).astype(np.uint8)

    class_stats = []
    for i, name in enumerate(CLASS_NAMES):
        if counts[i] > 0:
            pct = (counts[i] / max(total, 1)) * 100.0
            class_stats.append((name, pct, counts[i]))

    class_stats.sort(key=lambda x: x[2], reverse=True)
    top = class_stats[:4]
    top_text = " | ".join([f"{name}: {pct:.1f}%" for name, pct, _ in top])
    if not top_text:
        top_text = "Top classes: N/A"
    else:
        top_text = f"Top classes: {top_text}"

    blended_img = Image.fromarray(blended)
    bar = build_text_bar(blended_img.width, top_text)
    final = Image.new("RGB", (blended_img.width, blended_img.height + bar.height))
    final.paste(blended_img, (0, 0))
    final.paste(bar, (0, blended_img.height))

    out_path = image_path.with_name(f"{image_path.stem}_pure_map.png")
    final.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
