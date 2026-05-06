"""
classify_gui.py
===============
Tkinter GUI for satellite land-use classification.
Upload an image, pick a model, click Classify, see the overlay result.

Features:
    - Sliding-window inference with batch processing
    - Optional confidence thresholding for non-pure models
    - Hard argmax mode for the pure EuroSAT model
    - Side-by-side original vs classified view
    - Class legend with color swatches
    - Progress bar + class distribution summary
"""

import os
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from pathlib import Path

import numpy as np
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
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
    "SeaLake": (0, 0, 205),
}

PURE_MODEL = "eurosat_resnet50_pure_best.pth"

MODELS = {
    "EuroSAT Pure (eurosat_resnet50_pure_best.pth)": PURE_MODEL,
    "EuroSAT Original (eurosat_resnet50_best.pth)": "eurosat_resnet50_best.pth",
}

PATCH_SIZE = 64
STRIDE = 32
ALPHA = 0.5
BATCH_SIZE = 256
DISPLAY_MIN = 200
CONFIDENCE_THRESHOLD = 0.50   # Minimum confidence to assign a class


def build_transform():
    return transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_model(weights_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(2048, len(CLASS_NAMES))
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    return model


def compute_starts(length, patch_size, stride):
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def run_inference(image, model, transform, device, progress_callback=None,
                  use_confidence_blending=True):
    """Run sliding-window inference.

    If use_confidence_blending is True, blends top-2 class colors when
    confidence is low. If False, uses hard argmax with no color mixing.
    """
    image_np = np.array(image, dtype=np.uint8)
    h, w = image_np.shape[:2]

    y_starts = compute_starts(h, PATCH_SIZE, STRIDE)
    x_starts = compute_starts(w, PATCH_SIZE, STRIDE)
    total = len(y_starts) * len(x_starts)

    if use_confidence_blending:
        color_sum = np.zeros((h, w, 3), dtype=np.float32)
        hit_count = np.zeros((h, w, 1), dtype=np.float32)
        class_counter = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    else:
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        class_counter = np.zeros(len(CLASS_NAMES), dtype=np.int64)

    patch_tensors = []
    patch_positions = []
    processed = 0

    def flush():
        nonlocal processed
        if not patch_tensors:
            return
        batch = torch.stack(patch_tensors, dim=0).to(device)
        with torch.no_grad():
            logits = model(batch)

        if use_confidence_blending:
            probs = F.softmax(logits, dim=1)
            top2_probs, top2_idx = probs.topk(2, dim=1)
            top2_probs = top2_probs.cpu().numpy()
            top2_idx = top2_idx.cpu().numpy()

            for i, (xp, yp) in enumerate(patch_positions):
                p1, p2 = top2_probs[i, 0], top2_probs[i, 1]
                c1, c2 = int(top2_idx[i, 0]), int(top2_idx[i, 1])

                if p1 >= CONFIDENCE_THRESHOLD:
                    color = np.array(CLASS_COLORS[CLASS_NAMES[c1]], dtype=np.float32)
                    class_counter[c1] += 1.0
                else:
                    color1 = np.array(CLASS_COLORS[CLASS_NAMES[c1]], dtype=np.float32)
                    color2 = np.array(CLASS_COLORS[CLASS_NAMES[c2]], dtype=np.float32)
                    w1 = p1 / (p1 + p2)
                    w2 = p2 / (p1 + p2)
                    color = w1 * color1 + w2 * color2
                    class_counter[c1] += w1
                    class_counter[c2] += w2

                color_sum[yp:yp + PATCH_SIZE, xp:xp + PATCH_SIZE] += color
                hit_count[yp:yp + PATCH_SIZE, xp:xp + PATCH_SIZE] += 1.0
        else:
            preds = logits.argmax(dim=1).cpu().numpy()
            for (xp, yp), pred in zip(patch_positions, preds):
                color = np.array(CLASS_COLORS[CLASS_NAMES[int(pred)]], dtype=np.uint8)
                overlay[yp:yp + PATCH_SIZE, xp:xp + PATCH_SIZE] = color
                class_counter[int(pred)] += 1

        processed += len(patch_tensors)
        patch_tensors.clear()
        patch_positions.clear()
        if progress_callback:
            progress_callback(min(processed, total), total)

    for y in y_starts:
        for x in x_starts:
            patch = image.crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE))
            patch_tensors.append(transform(patch))
            patch_positions.append((x, y))
            if len(patch_tensors) >= BATCH_SIZE:
                flush()
    flush()

    if use_confidence_blending:
        overlay = (color_sum / np.clip(hit_count, 1.0, None)).astype(np.uint8)
    blended = ((1.0 - ALPHA) * image_np + ALPHA * overlay).clip(0, 255).astype(np.uint8)

    # Normalize class_counter to integers for display
    class_counter_int = np.rint(class_counter).astype(np.int64) if use_confidence_blending else class_counter
    return Image.fromarray(blended), class_counter_int, total


def resize_for_display(img, target_w, target_h):
    """Resize image to fit within target_w x target_h while preserving aspect."""
    w, h = img.size
    target_w = max(target_w, DISPLAY_MIN)
    target_h = max(target_h, DISPLAY_MIN)
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return img.resize((new_w, new_h), Image.LANCZOS)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("EuroSAT Satellite Classifier")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)

        self.image_path = None
        self.original_image = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = build_transform()

        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("TLabel", background="#1e1e2e", foreground="white", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"), foreground="#cdd6f4")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#a6adc8")
        style.configure("TCombobox", font=("Segoe UI", 10))

        # --- Top bar ---
        top = tk.Frame(self.root, bg="#1e1e2e", pady=8, padx=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Satellite Land-Use Classifier", style="Title.TLabel").pack(side=tk.LEFT)

        # --- Controls ---
        ctrl = tk.Frame(self.root, bg="#1e1e2e", padx=10, pady=4)
        ctrl.pack(fill=tk.X)

        ttk.Button(ctrl, text="Browse Image", command=self._browse).pack(side=tk.LEFT, padx=(0, 8))

        self.model_var = tk.StringVar()
        model_names = list(MODELS.keys())
        default = None
        for name in model_names:
            if Path(MODELS[name]).exists():
                default = name
                break
        if default is None:
            default = model_names[0]
        self.model_var.set(default)
        self.model_combo = ttk.Combobox(ctrl, textvariable=self.model_var,
                                        values=model_names, state="readonly", width=50)
        self.model_combo.pack(side=tk.LEFT, padx=(0, 8))

        self.classify_btn = ttk.Button(ctrl, text="Classify", command=self._classify)
        self.classify_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.save_btn = ttk.Button(ctrl, text="Save Result", command=self._save, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT)

        # --- Legend (inline) ---
        legend_frame = tk.Frame(ctrl, bg="#1e1e2e")
        legend_frame.pack(side=tk.LEFT, padx=(20, 0))

        for i, name in enumerate(CLASS_NAMES):
            r, g, b = CLASS_COLORS[name]
            hex_color = f"#{r:02x}{g:02x}{b:02x}"

            box = tk.Frame(legend_frame, bg="#1e1e2e")
            box.pack(side=tk.LEFT, padx=4)

            swatch = tk.Canvas(box, width=12, height=12, bg=hex_color,
                               highlightthickness=1, highlightbackground="#45475a")
            swatch.pack(side=tk.LEFT, padx=(0, 3))

            tk.Label(box, text=name, bg="#1e1e2e", fg="#a6adc8",
                     font=("Segoe UI", 8)).pack(side=tk.LEFT)

        # --- Status ---
        status_frame = tk.Frame(self.root, bg="#1e1e2e", padx=10, pady=2)
        status_frame.pack(fill=tk.X)

        self.status_var = tk.StringVar(value="Ready. Browse an image to begin.")
        ttk.Label(status_frame, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT)

        self.progress = ttk.Progressbar(status_frame, length=200, mode="determinate")
        self.progress.pack(side=tk.RIGHT)

        # --- Image panels ---
        panels = tk.Frame(self.root, bg="#1e1e2e", padx=10, pady=6)
        panels.pack(fill=tk.BOTH, expand=True)

        panels.grid_columnconfigure(0, weight=1, uniform="group1")
        panels.grid_columnconfigure(1, weight=1, uniform="group1")
        panels.grid_rowconfigure(0, weight=1)

        # Left panel - original
        left = tk.LabelFrame(panels, text="Original Image", bg="#181825",
                             fg="#cdd6f4", font=("Segoe UI", 10, "bold"), padx=4, pady=4)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 4))

        self.original_canvas = tk.Label(left, bg="#181825", text="No image loaded",
                                        fg="#585b70", font=("Segoe UI", 11))
        self.original_canvas.pack(fill=tk.BOTH, expand=True)
        self._left_panel = left

        # Right panel - result
        right = tk.LabelFrame(panels, text="Classification Result", bg="#181825",
                              fg="#cdd6f4", font=("Segoe UI", 10, "bold"), padx=4, pady=4)
        right.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        self.result_canvas = tk.Label(right, bg="#181825", text="Click Classify to see result",
                                      fg="#585b70", font=("Segoe UI", 11))
        self.result_canvas.pack(fill=tk.BOTH, expand=True)
        self._right_panel = right

        # Bind resize to redraw images at full panel size
        self._resize_timer = None
        self.root.bind("<Configure>", self._on_resize)

        # --- Model info bar ---
        self.model_info_var = tk.StringVar(value="")
        info_bar = tk.Frame(self.root, bg="#11111b", pady=4, padx=10)
        info_bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(info_bar, textvariable=self.model_info_var,
                  style="Status.TLabel").pack(side=tk.LEFT)

        self.device_label = ttk.Label(info_bar, text=f"Device: {self.device}",
                                      style="Status.TLabel")
        self.device_label.pack(side=tk.RIGHT)

        # Store references for ImageTk (prevent garbage collection)
        self._orig_photo = None
        self._result_photo = None
        self._result_image = None

    def _get_panel_size(self):
        """Get available pixel dimensions for each image panel."""
        self.root.update_idletasks()
        pw = self._left_panel.winfo_width() - 12
        ph = self._left_panel.winfo_height() - 30
        return max(pw, DISPLAY_MIN), max(ph, DISPLAY_MIN)

    def _refresh_images(self):
        """Redraw both images to fill their panels."""
        pw, ph = self._get_panel_size()
        if self.original_image is not None:
            display = resize_for_display(self.original_image, pw, ph)
            self._orig_photo = ImageTk.PhotoImage(display)
            self.original_canvas.configure(image=self._orig_photo)
        if self._result_image is not None:
            display = resize_for_display(self._result_image, pw, ph)
            self._result_photo = ImageTk.PhotoImage(display)
            self.result_canvas.configure(image=self._result_photo)

    def _on_resize(self, event):
        if self._resize_timer is not None:
            self.root.after_cancel(self._resize_timer)
        self._resize_timer = self.root.after(150, self._refresh_images)

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select Satellite Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        self.image_path = path
        self.original_image = Image.open(path).convert("RGB")
        w, h = self.original_image.size

        pw, ph = self._get_panel_size()
        display = resize_for_display(self.original_image, pw, ph)
        self._orig_photo = ImageTk.PhotoImage(display)
        self.original_canvas.configure(image=self._orig_photo, text="")

        self.result_canvas.configure(image="", text="Click Classify to see result")
        self._result_photo = None
        self._result_image = None
        self.save_btn.configure(state=tk.DISABLED)

        self.status_var.set(f"Loaded: {Path(path).name} ({w}x{h})")
        self.model_info_var.set("")

    def _classify(self):
        if self.original_image is None:
            self.status_var.set("No image loaded. Click Browse first.")
            return

        self.classify_btn.configure(state=tk.DISABLED)
        self.progress["value"] = 0

        model_name = self.model_var.get()
        weights_file = MODELS[model_name]

        if not Path(weights_file).exists():
            self.status_var.set(f"Error: Model file not found: {weights_file}")
            self.classify_btn.configure(state=tk.NORMAL)
            return

        self.status_var.set(f"Loading model: {weights_file} ...")
        self.root.update_idletasks()

        # Run inference in a thread to keep UI responsive
        use_confidence_blending = weights_file != PURE_MODEL
        thread = threading.Thread(
            target=self._run_inference_thread,
            args=(weights_file, model_name, use_confidence_blending),
            daemon=True,
        )
        thread.start()

    def _run_inference_thread(self, weights_file, model_name, use_confidence_blending):
        try:
            model = load_model(weights_file, self.device)
            self.root.after(0, lambda: self.status_var.set("Running sliding-window inference..."))

            def progress_cb(done, total):
                pct = (done / total) * 100
                self.root.after(0, lambda p=pct: self.progress.configure(value=p))

            result_img, class_counts, total_patches = run_inference(
                self.original_image,
                model,
                self.transform,
                self.device,
                progress_cb,
                use_confidence_blending,
            )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._result_image = result_img

            # Build summary
            top_classes = sorted(enumerate(class_counts.tolist()),
                                 key=lambda x: -x[1])[:5]
            summary_parts = []
            for idx, count in top_classes:
                if count > 0:
                    pct = count / total_patches * 100
                    summary_parts.append(f"{CLASS_NAMES[idx]}: {pct:.1f}%")
            summary = " | ".join(summary_parts)

            def update_ui():
                pw, ph = self._get_panel_size()
                display = resize_for_display(result_img, pw, ph)
                self._result_photo = ImageTk.PhotoImage(display)
                self.result_canvas.configure(image=self._result_photo, text="")
                self.progress["value"] = 100
                self.status_var.set(f"Done ({total_patches} patches). Top: {summary}")
                mode_label = "Hard argmax" if not use_confidence_blending else "Confidence blend"
                self.model_info_var.set(f"Model used: {model_name} | Mode: {mode_label}")
                self.classify_btn.configure(state=tk.NORMAL)
                self.save_btn.configure(state=tk.NORMAL)

            self.root.after(0, update_ui)

        except Exception as e:
            self.root.after(0, lambda: self.status_var.set(f"Error: {e}"))
            self.root.after(0, lambda: self.classify_btn.configure(state=tk.NORMAL))

    def _save(self):
        if self._result_image is None:
            return

        stem = Path(self.image_path).stem
        default_name = f"{stem}_result.png"
        path = filedialog.asksaveasfilename(
            title="Save Result Image",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All files", "*.*")],
        )
        if path:
            self._result_image.save(path)
            self.status_var.set(f"Saved: {path}")


if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1200x700")
    root.state("zoomed")  # start maximized on Windows
    app = App(root)
    root.mainloop()
