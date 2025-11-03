import pandas as pd
import cv2
import numpy as np
import shutil
from pathlib import Path
from typing import Optional, Dict, Tuple
import json

import random

GREEN_RGB = (0, 255, 0)
RED_RGB   = (255, 0, 0)
BLACK_RGB = (0, 0, 0)

# 약간의 색 편차 허용 범위
COLOR_RANGES = {
    1: {"lower": (0, 180, 0),   "upper": (80, 255, 80)},    # green → benign → class 1
    2: {"lower": (180, 0, 0),   "upper": (255, 80, 80)},    # red   → malignant → class 2
    0: {"lower": (0, 0, 0),     "upper": (30, 30, 30)},     # black → background → class 0
}

POSSIBLE_PATIENT_COLS = [
    "id", "src_image", "src_mask", "src_h", "src_w", "pad_size", 
    "label", "Doppler", "Marks", "Combined", "__stem_Image__"
]

# =============== 공통 유틸 ===============
def normalize_label(x: str) -> str:
    """INFO.csv의 'Label' 값을 benign/malignant/normal로 표준화"""
    if x is None or (isinstance(x, float) and np.isnan(x)):  # NaN
        return "normal"
    s = str(x).strip().lower()
    if "malig" in s or s == "m":
        return "malignant"
    if "benign" in s or s == "b":
        return "benign"
    if "normal" in s or "healthy" in s or s == "n":
        return "normal"
    # 기타 값은 보호적으로 normal
    return "normal"

def read_info_csv(info_csv_path: Path) -> Optional[pd.DataFrame]:
    if not info_csv_path.exists():
        print(f"[WARN] INFO.csv not found at: {info_csv_path}")
        return None
    try:
        df = pd.read_csv(info_csv_path, delimiter=";")
        print(f"[INFO] INFO.csv loaded with shape: {df.shape}")
        return df
    except Exception as e:
        print(f"[WARN] Failed to parse INFO.csv: {e}")
        return None
    
def find_image_mask_pairs(in_root: Path) -> pd.DataFrame:
    all_files = list(in_root.rglob("*"))
    img_exts  = {".png"}
    mask_exts = img_exts

    image_files = [p for p in all_files
                   if p.suffix.lower() in img_exts and "mask" not in p.stem.lower() and "mask" not in p.as_posix().lower()]
    mask_files  = [p for p in all_files
                   if p.suffix.lower() in mask_exts and ("mask" in p.stem.lower() or "mask" in p.as_posix().lower())]
    
    def key(p: Path) -> str:
        return p.stem.lower()
    
    img_map = {key(p): p for p in image_files}
    mask_map = {key(p): p for p in mask_files}

    rows = []
    for k, img_p in img_map.items():
        m = mask_map.get(k, None)
        if m is not None:
            rows.append({"image_path": str(img_p), "mask_path": str(m)})

    if not rows:
        for img_p in image_files:
            k = key(img_p)
            candidates = [p for p in mask_files if key(p).startswith(k)]
            if candidates:
                rows.append({"image_path": str(img_p), "mask_path": str(candidates[0])})

    df = pd.DataFrame(rows).drop_duplicates()
    print(f"[INFO] Paired {len(df)} image-mask items.")
    return df

def pad_to_square(img: np.ndarray, target_side: int = 1024, pad_value: int = 0) -> np.ndarray:
    if img.ndim == 2:
        H, W =img.shape
        C = None
    else:
        H, W, C = img.shape

    if H > target_side or W > target_side:
        raise ValueError(f"Input largetr than target_side : got {(H, W)}, target={target_side}")
    
    top = (target_side - H) // 2
    bottom = target_side - H - top
    left = (target_side - W) // 2
    right = target_side - W - left

    if img.ndim == 2:
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
    else:
        if isinstance(pad_value, (int, float)):
            pad_val = [pad_value] * C
        else:
            pad_val = pad_value
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_val)
    return padded

def safe_imread(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
    if img is None:
        raise FileNotFoundError(f"Failed to read: {path}")
    return img

def to_three_channel_if_needed(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def rgb_mask_to_class(mask_rgb: np.ndarray) -> np.ndarray:
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3:
        raise ValueError("Mask must be RGB (H,W,3).")

    mask_class = np.zeros(mask_rgb.shape[:2], dtype=np.uint8)

    for cls, rng in COLOR_RANGES.items():
        lower = np.array(rng["lower"], dtype=np.uint8)
        upper = np.array(rng["upper"], dtype=np.uint8)
        m = cv2.inRange(mask_rgb, lower, upper)
        mask_class[m > 0] = cls

    pure_colors = {
        0: np.array(BLACK_RGB, dtype=np.uint8),
        1: np.array(GREEN_RGB, dtype=np.uint8),
        2: np.array(RED_RGB,   dtype=np.uint8),
    }
    undecided = (mask_class == 0) & (cv2.inRange(mask_rgb, np.array([0,0,0], np.uint8), np.array([0,0,0], np.uint8)) == 0)
    coords = np.column_stack(np.where(undecided))
    for y, x in coords:
        px = mask_rgb[y, x].astype(np.int32)
        best_cls, best_dist = 0, 10**9
        for cls, color in pure_colors.items():
            dist = int(np.abs(px - color).sum())
            if dist < best_dist:
                best_dist = dist
                best_cls = cls
        mask_class[y, x] = best_cls

    return mask_class

def derive_coarse_label(mask_class: np.ndarray) -> str:
    if (mask_class == 2).any():
        return "malignant"
    elif (mask_class == 1).any():
        return "benign"
    else:
        return "normal"

def process_one_pair(
        img_path: Path,
        mask_path: Path,
        out_img_dir: Path,
        out_msk_dir: Path,
        base_name:str
) -> Dict :
    img_raw = safe_imread(img_path)
    msk_rgb = safe_imread(mask_path)

    img_raw = to_three_channel_if_needed(img_raw)

    H, W = img_raw.shape[:2]
    img_resized = cv2.resize(img_raw, (512, 512), interpolation=cv2.INTER_AREA)
    msk_resized = cv2.resize(msk_rgb, (512, 512), interpolation=cv2.INTER_NEAREST)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)

    img_out_path = out_img_dir / f"{base_name}.png"
    msk_out_path = out_msk_dir / f"{base_name}.png"

    cv2.imwrite(str(img_out_path), img_resized)
    cv2.imwrite(str(msk_out_path), msk_resized)

    meta = {
        "id": base_name,
        "src_image": str(img_path),
        "src_mask": str(mask_path),
        "src_h": int(H),
        "src_w": int(W),
        "out_size": 512,
        "out_image": str(img_out_path),
        "out_mask": str(msk_out_path),
        "dataset_tag": "BUS_UCLM",
        "split": "unsplit"
    }
    return meta

def auto_merge_info(manifext_df: pd.DataFrame, info_df: pd.DataFrame) -> pd.DataFrame:
    if info_df is None:
        return merged_df
    
    merged_df = manifext_df.copy() 
    cand_cols = [c for c in info_df.columns if info_df[c].dtype == object]
    tmp = info_df.copy()
    key_found = False

    for c in cand_cols:
        try:
            tmp[f"__stem_{c}__"] = tmp[c].astype(str).str.replace(r"\.[^.]*$", "", regex=True).str.lower()
            merged_df["__stem_manifest__"] = merged_df["id"].astype(str).str.lower()
            join_df = merged_df.merge(tmp, left_on="__stem_manifest__", right_on=f"__stem_{c}__", how="left", suffixes=("", "_info"))
            if join_df[f"__stem_{c}__"].notna().sum() > 0:
                merged_df = join_df
                key_found = True
                break
        except Exception:
            pass
    if not key_found:
        print("[WARN] Failed to merge INFO.csv automatically. Proceeding without merge keys.")
    return merged_df

"""
def choose_patient_col(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        if c.lower() in POSSIBLE_PATIENT_COLS:
            return c
    return None


def random_group_split(
        df: pd.DataFrame,
        group_col: str,
        ratios: Tuple[float, float, float],
        seed: int
) -> pd.Series:
    rng = random.Random(seed)
    groups = list(df[group_col].astype(str).unique())
    rng.shuffle(groups)

    n = len(groups)
    n_train = int(round(ratios[0] * n))
    n_val   = int(round(ratios[1] * n))
    # 나머지를 test로
    n_test  = max(0, n - n_train - n_val)

    train_g = set(groups[:n_train])
    val_g   = set(groups[n_train:n_train+n_val])
    test_g  = set(groups[n_train+n_val:])

    split = []
    for g in df[group_col].astype(str):
        if g in train_g:
            split.append("train")
        elif g in val_g:
            split.append("val")
        else:
            split.append("test")
    return pd.Series(split, index=df.index)

def materialize_split_folders(
        df: pd.DataFrame,
        out_root: Path,
        img_col: str = "out_image",
        msk_col: str = "out_mask"
):
    for sp in ["train", "val", "test"]:
        df_sp = df[df["split"] == sp].copy()
        if df_sp.empty:
            print(f"[WARN] No samples for split={sp}")
            continue

        img_dst = out_root / sp / "images_224"
        msk_dst = out_root / sp / "masks_224"
        img_dst.mkdir(parents=True, exist_ok=True)
        msk_dst.mkdir(parents=True, exist_ok=True)

        for _, row in df_sp.iterrows():
            src_img = Path(row[img_col])
            src_msk = Path(row[msk_col])
            shutil.copy2(src_img, img_dst / src_img.name)
            shutil.copy2(src_msk, msk_dst / src_msk.name)

        df_sp.to_csv(out_root / f"manifest_{sp}.csv", index=False)
        print(f"[INFO] {sp}: {len(df_sp)} items | saved to {out_root / f'manifest_{sp}.csv'}")

"""

def main() :
    with open("../../config/data_process.json") as f:
        config = json.load(f)

    SEED = config["data_preprocess"]["random_seed"]

    MANIFEST_NAME = config["data_preprocess"]["manifest_name"]

    csv_path = Path(config["data_preprocess"]["info_path"])
    data_path = Path(config["data_preprocess"]["data_dir"])
    out_path = Path(config["data_preprocess"]["output_dir"])
    out_img_dir = out_path / "images_512"
    out_msk_dir = out_path / "masks_512"

    # 1) INFO.csv 로드
    info_df = read_info_csv(csv_path)

    # 2) 이미지-마스크 페어 찾기
    pairs_df = find_image_mask_pairs(data_path)

    # 3) 전처리
    metas = []
    for _, row in pairs_df.iterrows():
        img_p = Path(row["image_path"])
        msk_p = Path(row["mask_path"])
        base_id = img_p.stem

        try:
            meta = process_one_pair(img_p, msk_p, out_img_dir, out_msk_dir, base_id)
            if meta is None:
                continue  # 규격 불일치/마스크 불일치 → 제외
            metas.append(meta)
        except Exception as e:
            print(f"[ERROR] Failed: {img_p.name} / {msk_p.name} → {e}")

    manifest_df = pd.DataFrame(metas)

    # 4) INFO.csv와 자동 병합(가능하면)
    merged_df = auto_merge_info(manifest_df, info_df)
    if "Label" in merged_df.columns:
        merged_df["label"] = merged_df["Label"].apply(normalize_label)
        merged_df.drop("Label", axis=1)
    else:
        # INFO.csv에 Label이 정말 없다면 보호적으로 normal
        merged_df["label"] = "normal"

    # 5) split 부여 (우선 환자 단위)
    # rng = random.Random(SEED)
    # merged_df = merged_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # 섞기(안전)
    # patient_col = choose_patient_col(merged_df)
    # print(patient_col)

    # if patient_col:
    #     print(f"[INFO] Using group-wise split by '{patient_col}'")
    #     merged_df["split"] = random_group_split(
    #         merged_df, patient_col, (TRAIN_RATIO, VAL_RATIO, TEST_RATIO), SEED
    #     )

    # 6) manifest 저장(전체 + 분할별)
    mpath = out_path / "manifest.csv"
    if mpath.exists():
        old = pd.read_csv(mpath)
        cols  = set(merged_df.columns) | set(old.columns)
        for c in cols - set(old.columns): old[c] = np.nan
        for c in cols - set(merged_df.columns): merged_df[c] = np.nan
        merged = pd.concat([old, merged_df], ignore_index=True).drop_duplicates(subset=["id"], keep="first")
        merged.to_csv(mpath, index=False)
        print(f"[DONE] Appended to manifest: {mpath} ({len(merged)} rows)")
    else:
        merged_df.to_csv(mpath, index=False)
        print(f"[DONE] Saved manifest: {mpath} ({len(merged_df)} rows)")
    # 7) 실제 분할 폴더(파일 복사) 생성
    # materialize_split_folders(merged_df, out_path, img_col="out_image", msk_col="out_mask")
    # print("[DONE] Split folders created under:", out_path)

if __name__ == "__main__":
    main()