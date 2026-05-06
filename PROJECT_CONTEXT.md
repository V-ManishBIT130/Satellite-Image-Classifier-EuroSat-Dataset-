# EuroSAT Pure ResNet50 - Project Context

> Single source of truth for this repo. Focus: pure EuroSAT only.

---

## Project Overview

Goal: Highest-accuracy EuroSAT-only land-use classifier. No domain adaptation
and no mixed datasets.

Architecture: ResNet50 pretrained on ImageNet (IMAGENET1K_V2) and fully
fine-tuned on EuroSAT.

10 Classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
Pasture, PermanentCrop, Residential, River, SeaLake.

Tech Stack: Python, PyTorch, Tkinter (GUI).

Platform: Windows 11 + RTX 4060 GPU. Always use num_workers=0 and
if __name__ == '__main__' guard.

---

## Active Files

- train_pure_eurosat.py     # Pure EuroSAT training script (70/15/15 split)
- sliding_window_pure.py    # CLI inference (hard argmax, no blending)
- classify_gui.py           # GUI inference (hard argmax for pure model)
- split_indices.pkl         # Fixed split indices (seed 42)

Legacy/Archived (kept for reference only):
- archive/finetune_india.py, archive/extract_patches.py, archive/compare_maps.py
- archive/infer_sliding_window.py, archive/train_classifier.py
- archive/gee_export_mysore_dw.js, archive/gee_export_south_india.js
- archive/finetune_v3_curve.png, archive/india_confusion_matrix_v3.png
- archive/eurosat_resnet50_india_v3.pth
- data/IndiaSAT/, data/SouthIndia_Tiles/ (kept local, ignored)

---

## Dataset

Source: ./data/EuroSAT/ (ImageFolder structure)
27,000 images, 10 classes, 64x64 RGB patches.

Split: 70% train, 15% val, 15% test
Seed: 42
Split indices saved to split_indices.pkl for reproducibility.

---

## Training (Pure EuroSAT)

- Model: ResNet50 (IMAGENET1K_V2), fully fine-tuned (no freezing)
- Optimizer: AdamW, lr=3e-4, weight_decay=1e-4
- Scheduler: OneCycleLR, pct_start=0.3, anneal_strategy=cos
- Loss: CrossEntropyLoss(label_smoothing=0.1)
- Epochs: 30 with early stopping (patience=7)

Output model: eurosat_resnet50_pure_best.pth

---

## Inference

- GUI: classify_gui.py (select EuroSAT Pure)
- CLI: sliding_window_pure.py

No confidence blending. Hard argmax only.

---

## Model History

v1: eurosat_resnet50_best.pth (legacy base)
- 98.78% validation accuracy on EuroSAT

vPure: eurosat_resnet50_pure_best.pth (current)
- Best val accuracy: 98.77% (epoch 29)
- Test accuracy: 98.52% on 4,050 images

India adaptation models are deprecated and not used.

---

## How to Run

Training:
python train_pure_eurosat.py

GUI:
python classify_gui.py

CLI:
python sliding_window_pure.py "image.jpg" --stride 32 --alpha 0.6

---

## Change Log

2026-05-06
- Switched to pure EuroSAT-only training and inference.
- Added train_pure_eurosat.py and sliding_window_pure.py.
- GUI updated for hard argmax with the pure model.
