
import re
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

VALID_CLASSES = {"benign", "malignant", "normal"}

def normalize_label_from_name(name: str, fallback_dir: str = "") -> str:
    """
    파일명/폴더명에서 benign/malignant/normal 중 하나를 표준화해 추출.
    우선순위: 파일명 → 폴더명
    """
    def norm(s: str) -> str:
        s = s.lower()
        if "malig" in s: return "malignant"
        if "benign" in s: return "benign"
        if "normal" in s or "healthy" in s: return "normal"
        return ""
    lab = norm(name)
    if lab: return lab
    lab = norm(fallback_dir)
    return lab if lab else "normal"

def safe_imread_color(path:Path) -> np.ndarray:
    img=  cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img

def safe_imread_mask(path:Path) -> np.ndarray:
    """
    마스크는 저장 형식이 제각각일 수 있으므로 우선 그대로 로드.
    (3채널이면 유지, 4채널이면 BGR로 변환, 1채널이면 그대로)
    """
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"Failed to read mask: {path}")
    if m.ndim == 3 and m.shape[2] == 4:
        m = cv2.cvtColor(m, cv2.COLOR_BGRA2BGR)
    return m

def resize_pair(resizing_width:int, resizing_height:int, img: np.ndarray, msk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    img_resized = cv2.resize(img, (resizing_width, resizing_height), interpolation=cv2.INTER_AREA)
    msk_resized = cv2.resize(msk, (resizing_width, resizing_height), interpolation=cv2.INTER_NEAREST)
    return img_resized, msk_resized

def sanitize_stem(stem: str) -> str:
    # 공백/괄호 등 파일명에서 안전하게 쓰도록 일부 치환
    s = stem.strip().replace("/", "_").replace("\\", "_")
    s = re.sub(r"\s+", "_", s)
    s = s.replace("(", "(").replace(")", ")")
    return s

def collect_new_pairs(new_root: Path) -> List[Dict]:
    rows = []
    for cls_dir in new_root.iterdir():
        if not cls_dir.is_dir():
            continue

        # 원본(마스트 아님) 후보
        for img_p in cls_dir.glob("*.png"):
            stem = img_p.stem
            if stem.endswith("_mask"):
                continue
            mask_p = img_p.with_name(stem + "_mask.png")
            if not mask_p.exists():
                # 마스크 없는 경우 스킵
                print(f"[SKIP] Mask not found for {img_p}")
                continue

            rows.append({
                "image": str(img_p),
                "mask": str(mask_p),
                "stem": stem,
                "dir": cls_dir.name
            })
    print(f"[INFO] Found {len(rows)} pairs in new dataset.")
    return rows

def ingest_new_dataset(new_path:Path, out_path: Path, tag:str="ext") -> pd.DataFrame:
    out_img_dir = out_path / "images_512"
    out_msk_dir = out_path / "masks_512"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_new_pairs(new_path)
    metas = []

    for row in tqdm(pairs, desc="Ingest"):
        img_src = Path(row["image"])
        msk_src = Path(row["mask"])

        # 파일명/폴더명에서 라벨 표준화 추출
        label = normalize_label_from_name(img_src.stem, row["dir"])
        if label not in VALID_CLASSES:
            print(f"[SKIP] Unknown label for {img_src}: parsed '{label}'")
            continue

        stem = sanitize_stem(Path(row["image"]).stem)

        # 고유 id 구성 (충돌 방지)
        base_id = f"{tag}_{label}_{stem}"

        try:
            img = safe_imread_color(img_src)
            msk = safe_imread_mask(msk_src)
            H, W = img.shape[:2]

            img512, msk512 = resize_pair(512,512,img,msk)

            img_dst = out_img_dir / f"{base_id}.png"
            msk_dst = out_msk_dir / f"{base_id}.png"
            cv2.imwrite(str(img_dst), img512)
            cv2.imwrite(str(msk_dst), msk512)

            metas.append({
                "id": base_id,
                "label": label,               # 디렉토리명으로 라벨 부여
                "src_image": str(img_src),
                "src_mask": str(msk_src),
                "src_h": int(H),
                "src_w": int(W),
                "out_size": 512,
                "out_image": str(img_dst),
                "out_mask": str(msk_dst),
                "dataset_tag": "BUSI",
                "split": "unsplit"          # 기본값: 아직 스플릿 안 함
            })

        except Exception as e:
            print(f"[ERROR] Failed on {img_src.name}: {e}")

    df_new = pd.DataFrame(metas)
    print(f"[DONE] Ingested {len(df_new)} items.")
    return df_new

def merge_manifest(out_root: Path, df_new: pd.DataFrame, manifest_name: str= "manifest.csv") -> pd.DataFrame:
    mpath = out_root / manifest_name
    if mpath.exists():
        df_old = pd.read_csv(mpath)
        # 컬럼 정합을 위해 누락 컬럼 채우기
        for col in set(df_new.columns) - set(df_old.columns):
            df_old[col] = np.nan
        for col in set(df_old.columns) - set(df_new.columns):
            df_new[col] = np.nan
        df_all = pd.concat([df_old, df_new], ignore_index=True)

        # id 기준 중복 제거(기존 우선)
        df_all = df_all.drop_duplicates(subset=["id"], keep="first")
        df_all.to_csv(mpath, index=False)
        print(f"[MERGE] Updated manifest: {mpath} (total {len(df_all)} rows)")
        return df_all
    else:
        df_new.to_csv(mpath, index=False)
        print(f"[MERGE] Created new manifest: {mpath} (rows {len(df_new)})")
        return df_new
    
def main():
    new_path = Path("../../dataset/Dataset_BUSI_with_GT")
    out_path = Path("../../dataset/")
    if out_path.is_absolute():
        out_path.mkdir(parents=True, exist_ok=True)
    
    df_new = ingest_new_dataset(new_path, out_path, tag="BUSI")
    _ = merge_manifest(out_path, df_new, manifest_name="manifest.csv")


if __name__ == "__main__":
    main()