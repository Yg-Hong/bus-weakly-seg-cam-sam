# sam_refine_from_cam.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from segment_anything import sam_model_registry, SamPredictor
import time

@dataclass
class CFG:
    # ---- SAM ----
    sam_type: str = "vit_b"   # ["vit_b","vit_l","vit_h"]
    sam_ckpt: str = "./vit_b/weights/sam_vit_b_01ec64.pth"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Dataset / CAM outputs ----
    imgsz: int = 512
    dataset_root: Path = Path("../../dataset")   # 원본 데이터셋 루트
    split: str = "test"
    model_name: str = "efficientnet_b0"
    cam_method: str = "eigen"                    # ["gradcam","gradcampp","eigen","hires"]

    # CAM 산출물 경로(위 CAM 스크립트와 일치)
    cam_root: Path = Path("./runs/cam_eval")
    # mask_dir: ./runs/cam_eval/{model_name}/masks/{cam_method}/{split}
    # bbox_csv: ./runs/cam_eval/{model_name}/bboxes/{cam_method}/{split}/bboxes.csv

    # ---- Outputs ----
    out_dir: Path = Path("./sam_out")            # 최종 저장 루트
    save_overlay: bool = True

    # ---- Metrics config ----
    boundary_tol: int = 2        # Boundary-F1 허용 오차(±px)
    min_area_cc: int = 16        # bbox 복원 시 최소 면적

def _ensure_dirs(cfg: CFG):
    (cfg.out_dir / "mask").mkdir(parents=True, exist_ok=True)
    if cfg.save_overlay:
        (cfg.out_dir / "overlay").mkdir(parents=True, exist_ok=True)

def _img_path_from_id(cfg: CFG, _id: str) -> Path:
    return cfg.dataset_root / cfg.split / f"images_{cfg.imgsz}" / f"{_id}.png"

def _gt_path_from_id(cfg: CFG, _id: str) -> Path:
    return cfg.dataset_root / cfg.split / f"masks_{cfg.imgsz}" / f"{_id}.png"

def _mask_dir(cfg: CFG) -> Path:
    return cfg.cam_root / cfg.model_name / "masks" / cfg.cam_method / cfg.split

def _bbox_csv_path(cfg: CFG) -> Path:
    return cfg.cam_root / cfg.model_name / "bboxes" / cfg.cam_method / cfg.split / "bboxes.csv"

def _largest_bbox_from_mask(mask_u8: np.ndarray, min_area: int = 16) -> Optional[Tuple[int, int, int, int]]:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    areas = [cv2.contourArea(c) for c in cnts]
    i = int(np.argmax(areas))
    if areas[i] < min_area:
        return None
    x, y, w, h = cv2.boundingRect(cnts[i])
    return (x, y, x + w, y + h)  # x1,y1,x2,y2

# =============================
# Metrics
# =============================
def _to_bool(mask_u8: np.ndarray) -> np.ndarray:
    if mask_u8.dtype != np.uint8:
        mask_u8 = mask_u8.astype(np.uint8)
    return (mask_u8 > 127).astype(np.uint8)  # 0/1

def dice_iou(pred_u8: np.ndarray, gt_u8: np.ndarray) -> Tuple[float, float]:
    p = _to_bool(pred_u8)
    g = _to_bool(gt_u8)
    inter = int(np.logical_and(p == 1, g == 1).sum())
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    union = int(np.logical_or(p == 1, g == 1).sum())
    dice = (2 * inter) / (p_sum + g_sum + 1e-8)
    iou = inter / (union + 1e-8)
    return float(dice), float(iou)

def _boundary(mask01: np.ndarray) -> np.ndarray:
    # mask01: 0/1
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    er = cv2.erode((mask01 * 255).astype(np.uint8), k)
    bd = ((mask01 * 255).astype(np.uint8) - er) > 0
    return bd.astype(np.uint8)

def boundary_f1(pred_u8: np.ndarray, gt_u8: np.ndarray, tol: int = 2) -> Tuple[float, float, float]:
    p = _to_bool(pred_u8)
    g = _to_bool(gt_u8)
    pb = _boundary(p)
    gb = _boundary(g)
    if pb.sum() == 0 and gb.sum() == 0:
        return 1.0, 1.0, 1.0
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    pb_d = cv2.dilate(pb, se)
    gb_d = cv2.dilate(gb, se)
    tp_p = int((pb & gb_d).sum())
    tp_g = int((gb & pb_d).sum())
    prec = tp_p / max(int(pb.sum()), 1)
    rec = tp_g / max(int(gb.sum()), 1)
    f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
    return float(f1), float(prec), float(rec)

def centroid_in_gt(pred_u8: np.ndarray, gt_u8: np.ndarray) -> int:
    """
    CAM의 Peak-in-GT 대체 지표(이진 마스크용): 예측 마스크의 무게중심(centroid)이 GT 내부에 있으면 1, 아니면 0.
    """
    p = _to_bool(pred_u8)
    if p.sum() == 0:
        return 0
    ys, xs = np.where(p > 0)
    cy = int(np.round(np.mean(ys)))
    cx = int(np.round(np.mean(xs)))
    g = _to_bool(gt_u8)
    H, W = g.shape[:2]
    cx = max(0, min(cx, W - 1))
    cy = max(0, min(cy, H - 1))
    return int(g[cy, cx] > 0)

def main():
    cfg = CFG()
    _ensure_dirs(cfg)

    # Load SAM
    sam = sam_model_registry[cfg.sam_type](checkpoint=cfg.sam_ckpt)
    sam.to(device=cfg.device)
    predictor = SamPredictor(sam)

    # Inputs
    cam_mask_dir = _mask_dir(cfg)
    bbox_csv = _bbox_csv_path(cfg)
    assert cam_mask_dir.exists(), f"CAM mask dir not found: {cam_mask_dir}"

    # Read bbox table (있으면 사용, 없으면 마스크에서 복원)
    df_bbox = pd.read_csv(bbox_csv) if bbox_csv.exists() else None

    # Results accumulator
    rows: List[Dict] = []

    # 수집 대상 ID 목록(마스크 파일 기준)
    cam_mask_paths = sorted(cam_mask_dir.glob("*.png"))
    for mp in tqdm(cam_mask_paths, desc="SAM refine"):
        _id = mp.stem

        # 원본 이미지 & GT
        img_p = _img_path_from_id(cfg, _id)
        gt_p  = _gt_path_from_id(cfg, _id)
        if not img_p.exists():
            print(f"[skip] image missing: {img_p}")
            continue
        if not gt_p.exists():
            print(f"[skip] GT missing: {gt_p}")
            continue

        img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        gt_u8   = cv2.imread(str(gt_p),  cv2.IMREAD_GRAYSCALE)
        if gt_u8 is None:
            print(f"[skip] GT read fail: {gt_p}")
            continue
        H, W = img_bgr.shape[:2]

        # bbox 선택(1) CSV 우선
        box_xyxy = None
        if df_bbox is not None:
            row = df_bbox.loc[df_bbox["id"] == _id]
            if len(row) == 1:
                x1, y1, x2, y2 = map(int, row.iloc[0][["x1", "y1", "x2", "y2"]].tolist())
                if min(x1, y1, x2, y2) >= 0:
                    x1 = max(0, min(x1, W - 1)); y1 = max(0, min(y1, H - 1))
                    x2 = max(0, min(x2, W - 1)); y2 = max(0, min(y2, H - 1))
                    if x2 > x1 and y2 > y1:
                        box_xyxy = (x1, y1, x2, y2)

        # bbox 선택(2) CSV 없거나 무효 → CAM 마스크에서 복원
        if box_xyxy is None:
            cam_mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if cam_mask is None:
                print(f"[skip] CAM mask missing: {mp}")
                continue
            b = _largest_bbox_from_mask(cam_mask, min_area=cfg.min_area_cc)
            if b is None:
                print(f"[skip] bbox not found: {_id}")
                continue
            box_xyxy = b

        # SAM 추론 + 성능/리소스 측정
        predictor.set_image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        box = np.array([list(box_xyxy)], dtype=np.float32)  # (1,4) [x1,y1,x2,y2]

        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
            mem0 = torch.cuda.memory_allocated()
        t0 = time.perf_counter()

        masks, scores, _ = predictor.predict(
            point_coords=None, point_labels=None, box=box, multimask_output=True
        )

        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
            mem1 = torch.cuda.memory_allocated()
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        vram_gb = ((mem1 - mem0) / (1024 ** 3)) if cfg.device.startswith("cuda") else 0.0

        j = int(np.argmax(scores))
        pred_u8 = (masks[j].astype(np.uint8) * 255)

        # 저장
        cv2.imwrite(str(cfg.out_dir / "mask" / f"{_id}.png"), pred_u8)
        if cfg.save_overlay:
            ov = img_bgr.copy()
            ov[pred_u8 > 0] = (0.6 * ov[pred_u8 > 0] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
            x1, y1, x2, y2 = map(int, box_xyxy)
            cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imwrite(str(cfg.out_dir / "overlay" / f"{_id}.jpg"), ov)

        # ===== Metrics =====
        dice, iou = dice_iou(pred_u8, gt_u8)
        bf1, bprec, brec = boundary_f1(pred_u8, gt_u8, tol=cfg.boundary_tol)
        cin_gt = centroid_in_gt(pred_u8, gt_u8)  # (CAM Peak-in-GT 대신) centroid-in-GT

        rows.append({
            "id": _id,
            "Dice": dice,
            "IoU": iou,
            "BF1": bf1,
            "BPrec": bprec,
            "BRec": brec,
            "CentroidInGT": cin_gt,
            "LatencyMS": latency_ms,
            "VRAMGB": vram_gb
        })

    # ===== Save metrics =====
    if not rows:
        print("No samples processed. Check inputs/paths.")
        return

    df = pd.DataFrame(rows)
    metrics_csv = cfg.out_dir / f"metrics_sam_{cfg.model_name}_{cfg.cam_method}_{cfg.split}.csv"
    df.to_csv(metrics_csv, index=False)

    # Summary
    summary = {
        "N": len(df),
        "Dice_mean": float(df["Dice"].mean()),
        "IoU_mean": float(df["IoU"].mean()),
        "BF1_mean": float(df["BF1"].mean()),
        "CentroidInGT_rate": float(df["CentroidInGT"].mean()),
        "LatencyMS_mean": float(df["LatencyMS"].mean()),
        "VRAMGB_mean": float(df["VRAMGB"].mean()),
    }
    summary_csv = cfg.out_dir / f"summary_sam_{cfg.model_name}_{cfg.cam_method}_{cfg.split}.csv"
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)

    # Pretty print
    print("\n=== SAM Performance Summary ===")
    print(pd.DataFrame([summary]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved per-image metrics → {metrics_csv}")
    print(f"Saved summary → {summary_csv}")

if __name__ == "__main__":
    main()
