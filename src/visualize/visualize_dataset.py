#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize preprocessed BUS-UCLM + BUSI dataset

- 읽기: manifest.csv (또는 manifest_train/val/test.csv)
- 필터: --split(train|val|test|unsplit|all), --label(benign|malignant|normal|all)
- 출력: 클래스 분포 요약, 병변 면적 히스토그램(선택), 샘플 그리드(overlay)
- 마스크 해석:
   * BUS-UCLM: RGB 마스크(녹색=benign, 빨강=malignant)
   * BUSI: 보통 이진 마스크 → label 컬럼(benign/malignant)에 따라 색상 부여
"""

import argparse, math, os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

# =========================
# Config / Palette
# =========================
PALETTE_BGR = {
    0: (0, 0, 0),        # background
    1: (0, 255, 0),      # benign   -> green
    2: (0, 0, 255),      # malignant-> red
}
LABEL_TO_CLS = {"normal": 0, "benign": 1, "malignant": 2}

# BUS-UCLM RGB tolerance for green/red (BGR here)
BGR_RANGES = {
    1: {"lower": (0, 180, 0),  "upper": (80, 255, 80)},   # green → benign
    2: {"lower": (0, 0, 180),  "upper": (80, 80, 255)},   # red   → malignant
}

# =========================
# I/O
# =========================
def imread_color(p: Path) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img

def imread_mask_any(p: Path) -> np.ndarray:
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(p)
    # BGRA -> BGR
    if m.ndim == 3 and m.shape[2] == 4:
        m = cv2.cvtColor(m, cv2.COLOR_BGRA2BGR)
    return m

# =========================
# Mask decoding
# =========================
def rgb_mask_to_classes_busuclm(mask_bgr: np.ndarray) -> np.ndarray:
    """Return HxW uint8: 0=bg,1=benign,2=malignant using color thresholds."""
    h, w = mask_bgr.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)
    for cls, rng in BGR_RANGES.items():
        lo = np.array(rng["lower"], dtype=np.uint8)
        hi = np.array(rng["upper"], dtype=np.uint8)
        m = cv2.inRange(mask_bgr, lo, hi)  # 0/255
        out[m > 0] = cls
    return out

def generic_mask_to_classes(mask: np.ndarray, label: str) -> np.ndarray:
    """
    Fallback for BUSI or unknown mask formats.
    - If mask is gray or binary: non-zero -> lesion; class from 'label'.
    - If mask is 3ch but not color-coded (UCLM-style), treat non-black pixels as lesion.
    """
    h, w = mask.shape[:2]
    out = np.zeros((h, w), dtype=np.uint8)

    if mask.ndim == 2:
        lesion = mask > 0
    else:
        # any non-black pixel
        lesion = np.any(mask > 0, axis=2)

    lesion_cls = LABEL_TO_CLS.get(label, 0)
    out[lesion] = lesion_cls
    return out

def decode_mask(mask: np.ndarray, label: str) -> np.ndarray:
    """
    Try BUS-UCLM color decoding; if fails (no green/red found), fall back to generic.
    """
    if mask.ndim == 3 and mask.shape[2] == 3:
        clsmap = rgb_mask_to_classes_busuclm(mask)
        if (clsmap > 0).any():
            return clsmap
        # fallback if color thresholds didn't catch anything
        return generic_mask_to_classes(mask, label)
    else:
        return generic_mask_to_classes(mask, label)

# =========================
# Visualization helpers
# =========================
def colorize_classes(clsmap: np.ndarray) -> np.ndarray:
    """HxW -> HxWx3(BGR) color map."""
    h, w = clsmap.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c, bgr in PALETTE_BGR.items():
        if c == 0: 
            continue
        color[clsmap == c] = bgr
    return color

def overlay_mask(img_bgr: np.ndarray, clsmap: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """
    병변 영역(clsmap>0)에만 색 오버레이를 적용.
    - 병변 픽셀이 없으면 원본 그대로 반환.
    - addWeighted는 전체 프레임에 적용 후, 병변 위치에만 결과를 반영(빈 배열 이슈 회피).
    """
    # 색맵 생성 (uint8, img와 동일 크기)
    color = colorize_classes(clsmap)

    # 병변 마스크
    lesion = clsmap > 0
    if not np.any(lesion):
        # 병변이 없으면 그대로 반환
        return img_bgr.copy()

    # 전체 프레임 블렌딩(같은 dtype/shape 보장)
    blended_full = cv2.addWeighted(img_bgr, 1.0 - alpha, color, alpha, 0.0)

    # 병변 위치에만 블렌딩 결과 반영
    out = img_bgr.copy()
    out[lesion] = blended_full[lesion]
    return out

def tile_images(images: List[np.ndarray], cols: int, pad: int = 8, bg=255) -> np.ndarray:
    """Make a grid from equally-sized images (H,W,3)."""
    if not images:
        return None
    h, w = images[0].shape[:2]
    rows = math.ceil(len(images) / cols)
    grid = np.full((rows * h + (rows + 1) * pad, cols * w + (cols + 1) * pad, 3), bg, dtype=np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        y = r * h + (r + 1) * pad
        x = c * w + (c + 1) * pad
        grid[y:y + h, x:x + w] = im
    return grid

def draw_caption(img: np.ndarray, text: str, bg_color=(0,0,0), fg_color=(255,255,255)) -> np.ndarray:
    out = img.copy()
    pad, th = 6, 1
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.5
    (tw, th_text), _ = cv2.getTextSize(text, font, fs, 1)
    cv2.rectangle(out, (0,0), (tw + 2*pad, th_text + 2*pad), bg_color, -1)
    cv2.putText(out, text, (pad, th_text + pad), font, fs, fg_color, 1, cv2.LINE_AA)
    return out

# =========================
# Stats
# =========================
def compute_basic_stats(df: pd.DataFrame) -> pd.DataFrame:
    cnt = df["label"].value_counts(dropna=False).rename_axis("label").reset_index(name="count")
    cnt["ratio"] = cnt["count"] / max(1, len(df))
    return cnt

def lesion_area_ratio(clsmap: np.ndarray) -> float:
    total = clsmap.size
    lesion = (clsmap > 0).sum()
    return (lesion / total) if total else 0.0

# =========================
# Main visualize routine
# =========================
def visualize(root: Path, manifest: Path, split: str, label_filter: str, num: int, cols: int,
              out_dir: Path, seed: int, save_stats: bool, per_label: bool):
    out_dir.mkdir(parents=True, exist_ok=True)

    # load manifest
    df = pd.read_csv(manifest)
    if "label" not in df.columns:
        raise ValueError("manifest must contain a 'label' column.")
    if "out_image" not in df.columns or "out_mask" not in df.columns:
        raise ValueError("manifest must contain 'out_image' and 'out_mask' columns.")

    # filter by split
    if split != "all":
        if "split" not in df.columns:
            print("[WARN] 'split' column not found; ignoring --split filter.")
        else:
            df = df[df["split"].fillna("unsplit").str.lower() == split.lower()]
    # filter by label
    if label_filter != "all":
        df = df[df["label"].str.lower() == label_filter.lower()]

    if df.empty:
        print("[WARN] No rows after filtering.")
        return

    # shuffle
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # basic stats
    stats = compute_basic_stats(df)
    print("\n[Dataset Stats]")
    print(stats)

    if save_stats:
        stats.to_csv(out_dir / f"stats_{split}_{label_filter}.csv", index=False)

    # choose rows to visualize
    def render_rows(rows: pd.DataFrame, title: str, fname: str):
        ims = []
        for _, r in tqdm(rows.iterrows(), total=len(rows), desc=title):
            img = imread_color(Path(r["out_image"]))
            msk = imread_mask_any(Path(r["out_mask"]))
            label = str(r["label"]).lower()
            clsmap = decode_mask(msk, label)
            ratio = lesion_area_ratio(clsmap) * 100.0
            ov = overlay_mask(img, clsmap, alpha=0.35)
            cap = f"{r['id']} | {label} | area={ratio:.2f}%"
            ov = draw_caption(ov, cap)
            ims.append(ov)
        grid = tile_images(ims, cols=cols, pad=8, bg=255)
        if grid is not None:
            cv2.imwrite(str(out_dir / fname), grid)
            print(f"[SAVE] {out_dir / fname}")

    if per_label:
        for lab in ["benign", "malignant", "normal"]:
            rows = df[df["label"].str.lower() == lab].head(num)
            if not rows.empty:
                render_rows(rows, f"{lab}", f"samples_{split}_{lab}.png")
    else:
        rows = df.head(num)
        render_rows(rows, f"samples_{split}_{label_filter}", f"samples_{split}_{label_filter}.png")

    # optional: lesion area histogram
    try:
        ratios = []
        for _, r in df.head(min(len(df), max(num, 128))).iterrows():
            img = imread_color(Path(r["out_image"]))  # not used, but ensures path valid
            msk = imread_mask_any(Path(r["out_mask"]))
            label = str(r["label"]).lower()
            clsmap = decode_mask(msk, label)
            ratios.append(lesion_area_ratio(clsmap))
        plt.figure()
        plt.hist(np.array(ratios)*100.0, bins=20)
        plt.xlabel("Lesion area (%)")
        plt.ylabel("Count")
        plt.title(f"Lesion area histogram [{split}/{label_filter}]")
        plt.tight_layout()
        plt.savefig(out_dir / f"lesion_area_hist_{split}_{label_filter}.png", dpi=150)
        plt.close()
        print(f"[SAVE] {out_dir / f'lesion_area_hist_{split}_{label_filter}.png'}")
    except Exception as e:
        print(f"[WARN] histogram failed: {e}")

def auto_manifest_path(root: Path, split: str) -> Path:
    if split in {"train", "val", "test"}:
        p = root / f"manifest_{split}.csv"
        if p.exists():
            return p
    return root / "manifest.csv"

def main():
    ap = argparse.ArgumentParser(description="Visualize preprocessed BUS dataset")
    ap.add_argument("--root", type=str, required=True, help="Dataset root (contains images_512, masks_512, manifest*.csv)")
    ap.add_argument("--manifest", type=str, default="", help="Path to manifest csv (default: auto by split or root/manifest.csv)")
    ap.add_argument("--split", type=str, default="all", choices=["all","unsplit","train","val","test"], help="Filter by split")
    ap.add_argument("--label", type=str, default="all", choices=["all","benign","malignant","normal"], help="Filter by label")
    ap.add_argument("--num", type=int, default=16, help="Number of samples to visualize")
    ap.add_argument("--cols", type=int, default=4, help="Grid columns")
    ap.add_argument("--out_dir", type=str, default="vis", help="Output directory under root")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_stats", action="store_true")
    ap.add_argument("--per_label", action="store_true", help="Make one grid per label")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = root / args.out_dir

    manifest = Path(args.manifest) if args.manifest else auto_manifest_path(root, args.split)
    if not manifest.exists():
        raise FileNotFoundError(f"manifest not found: {manifest}")

    visualize(root, manifest, args.split, args.label, args.num, args.cols, out_dir, args.seed, args.save_stats, args.per_label)

if __name__ == "__main__":
    main()
