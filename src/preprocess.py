"""
Wheat Disease Detection — Preprocessing Script
================================================
Dataset classes : Brown rust | Healthy | Loose Smut | Septoria | Yellow rust
Input  : C:/Users/saxen/Downloads/archive (1)/Dataset/
Output : wheat_disease_detection/data/processed/  (train / val / test)
Split  : 70% train | 15% val | 15% test
Image  : 224x224 RGB JPEG
"""

import os
import shutil
import random
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

# ─────────────────────────────────────────────
#  CONFIGURATION  (edit only these paths)
# ─────────────────────────────────────────────
RAW_DIR    = r"C:/Users/saxen/Downloads/archive (1)/Dataset"
OUTPUT_DIR = r"D:/wheat_disease_detection/data/processed"
IMG_SIZE    = (224, 224)          # EfficientNetB3 / ResNet50 standard
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED        = 42                  # for reproducible splits
EXTENSIONS  = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

# ─────────────────────────────────────────────
#  CLASS MAP  (raw folder name → clean label)
# ─────────────────────────────────────────────
CLASS_MAP = {
    "Brown rust" : "brown_rust",
    "Healthy"    : "healthy",
    "Loose Smut" : "loose_smut",
    "Septoria"   : "septoria",
    "Yellow rust": "yellow_rust",
}

random.seed(SEED)
np.random.seed(SEED)

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def is_valid_image(path: str) -> bool:
    """Return True only if the file can be decoded by OpenCV."""
    try:
        img = cv2.imread(path)
        return img is not None and img.size > 0
    except Exception:
        return False


def process_image(src_path: str, dst_path: str) -> bool:
    """Read → resize → save as JPEG. Returns True on success."""
    try:
        img = cv2.imread(src_path)
        if img is None:
            return False
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # BGR → RGB
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)   # back to BGR for imwrite
        cv2.imwrite(dst_path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return True
    except Exception as e:
        print(f"    [ERROR] {src_path}: {e}")
        return False


def collect_images(folder: str) -> list[str]:
    """Recursively collect all image paths in a folder."""
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if Path(f).suffix.lower() in EXTENSIONS:
                paths.append(os.path.join(root, f))
    return paths


def split(items: list, train_r: float, val_r: float):
    """Shuffle and split a list into (train, val, test)."""
    random.shuffle(items)
    n = len(items)
    t = int(n * train_r)
    v = int(n * val_r)
    return items[:t], items[t:t+v], items[t+v:]

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*55)
    print("  Wheat Disease — Preprocessing Pipeline")
    print("="*55)

    # 1. Validate raw directory
    if not os.path.isdir(RAW_DIR):
        print(f"\n[FATAL] RAW_DIR not found:\n  {RAW_DIR}")
        return

    # 2. Create output split folders
    splits = ["train", "val", "test"]
    for split_name in splits:
        for label in CLASS_MAP.values():
            Path(os.path.join(OUTPUT_DIR, split_name, label)).mkdir(
                parents=True, exist_ok=True
            )

    summary      = defaultdict(lambda: {"found":0,"corrupt":0,"train":0,"val":0,"test":0})
    total_saved  = 0
    total_corrupt= 0

    # 3. Process each class
    for raw_name, label in CLASS_MAP.items():
        class_dir = os.path.join(RAW_DIR, raw_name)
        if not os.path.isdir(class_dir):
            print(f"\n[WARN] Folder not found, skipping: {raw_name}")
            continue

        print(f"\n{'─'*55}")
        print(f"  Class : {raw_name}  →  {label}")
        print(f"{'─'*55}")

        all_paths = collect_images(class_dir)
        print(f"  Images found  : {len(all_paths)}")

        # 4. Filter corrupt files
        valid_paths = []
        for p in all_paths:
            if is_valid_image(p):
                valid_paths.append(p)
            else:
                summary[label]["corrupt"] += 1
                total_corrupt += 1
                print(f"  [SKIP corrupt] {os.path.basename(p)}")

        summary[label]["found"] = len(all_paths)
        print(f"  Valid images  : {len(valid_paths)}")
        print(f"  Corrupt/skip  : {summary[label]['corrupt']}")

        # 5. Split
        train_p, val_p, test_p = split(valid_paths, TRAIN_RATIO, VAL_RATIO)
        print(f"  Split → train:{len(train_p)} | val:{len(val_p)} | test:{len(test_p)}")

        # 6. Process + save
        for split_name, paths in [("train", train_p), ("val", val_p), ("test", test_p)]:
            saved = 0
            for i, src in enumerate(paths):
                ext  = ".jpg"
                dst  = os.path.join(OUTPUT_DIR, split_name, label, f"{label}_{split_name}_{i:05d}{ext}")
                if process_image(src, dst):
                    saved += 1
                    total_saved += 1
            summary[label][split_name] = saved
            print(f"  ✓ {split_name:5s}: {saved} images saved")

    # 7. Final summary
    print("\n" + "="*55)
    print("  SUMMARY")
    print("="*55)
    print(f"  {'Class':<15} {'Found':>6} {'Corrupt':>8} {'Train':>7} {'Val':>6} {'Test':>6}")
    print(f"  {'─'*15} {'─'*6} {'─'*8} {'─'*7} {'─'*6} {'─'*6}")
    for label in CLASS_MAP.values():
        s = summary[label]
        print(f"  {label:<15} {s['found']:>6} {s['corrupt']:>8} "
              f"{s['train']:>7} {s['val']:>6} {s['test']:>6}")
    print(f"  {'─'*55}")
    print(f"  Total saved   : {total_saved}")
    print(f"  Total corrupt : {total_corrupt}")
    print(f"\n  Output saved to:\n  {os.path.abspath(OUTPUT_DIR)}")
    print("="*55)
    print("\n  Done! Your processed dataset is ready for training.\n")


if __name__ == "__main__":
    main()