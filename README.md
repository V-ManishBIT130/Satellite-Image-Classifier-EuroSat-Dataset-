# EuroSAT Pure ResNet50 Classifier

Pure EuroSAT-only land-use classification with a fully fine-tuned ResNet50.
No domain adaptation, no mixed datasets, and no confidence blending.

## Highlights
- Pure EuroSAT training with a fixed 70/15/15 split and seed 42
- Label smoothing (0.1) and OneCycleLR scheduler
- Tkinter GUI for interactive inference
- Sliding-window CLI for batch inference on large images

## Requirements
- Python 3.11
- Windows 11 (CUDA optional)

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset
Download EuroSAT (official source):

- https://madm.dfki.de/files/sentinel/EuroSAT.zip

Extract the zip and place the dataset in this folder structure:

```
./data/EuroSAT/
  AnnualCrop/
  Forest/
  HerbaceousVegetation/
  Highway/
  Industrial/
  Pasture/
  PermanentCrop/
  Residential/
  River/
  SeaLake/
```

The dataset is not included in git. See .gitignore.

## Train (pure EuroSAT)

```bash
python train_pure_eurosat.py
```

Outputs:
- eurosat_resnet50_pure_best.pth
- accuracy_curve_pure.png
- confusion_matrix_pure.png
- split_indices.pkl (reproducible split)

## Results (latest run)
- Best val accuracy: 98.77% (epoch 29)
- Test accuracy: 98.52% (4050 images)
- Per-class test accuracy:
  - AnnualCrop: 97.88%
  - Forest: 99.55%
  - HerbaceousVegetation: 99.34%
  - Highway: 98.21%
  - Industrial: 98.68%
  - Pasture: 97.66%
  - PermanentCrop: 96.57%
  - Residential: 99.11%
  - River: 97.60%
  - SeaLake: 100.00%

## GUI Inference

```bash
python classify_gui.py
```

Select the "EuroSAT Pure" model in the dropdown and run inference.

## CLI Sliding Window

```bash
python sliding_window_pure.py "image.jpg" --stride 32 --alpha 0.6
```

## Notes
- Windows safety: use num_workers=0 and guard with if __name__ == "__main__".
- Only EuroSAT data is used for training and evaluation.
- Large data and model files are intentionally ignored in git.
- Legacy India adaptation files are stored in archive/ (ignored by git).
