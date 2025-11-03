# cam_eval_compare.py
# Compare CAM methods: [gradcam, gradcampp, eigen, hires]
# Metrics: Dice, IoU, Boundary-F1(±2 px), Peak-in-GT; latency & VRAM delta
# Overlay export only when classifier predicts {benign, malignant}
from __future__ import annotations
from typing import Optional, List, Tuple, Dict
import time
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm
from PIL import Image
from tqdm import tqdm

from pytorch_grad_cam import GradCAM, EigenCAM, HiResCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image

# =============================
# Config
# =============================
class CFG:
    # data
    root = Path("../../dataset")
    manifest = root / "manifest.csv"   # columns: id, split, Label/label
    split_val = "val"
    split_test = "test"
    imgsz = 512
    label_col = "label"                
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)

    # model
    model_name = "efficientnet_b0"
    num_classes = 3
    checkpoint = Path(f"./{model_name}/checkpoints/best.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 4
    num_workers = 4

    # CAM methods
    # cam_methods = ["gradcam", "gradcampp", "eigen", "hires"]
    cam_methods = ["eigen"]

    # binarization on val
    topk = 0.20
    morph_k = 3
    min_area = 32
    boundary_tol = 2

    # outputs
    out_dir = Path("./runs/cam_eval")

    # overlays: only when predicted label in this set
    save_overlays = True
    allowed_overlay_labels = {"benign", "malignant"}

# =============================
# Utils: model and target layers
# =============================
class ClassifierFactory:
    @staticmethod
    def create(model_name: str, num_classes: int) -> nn.Module:
        return timm.create_model(model_name, pretrained=False, num_classes=num_classes)

    @staticmethod
    def load_ckpt(model: nn.Module, ckpt_path: Path) -> nn.Module:
        state = torch.load(str(ckpt_path), map_location="cpu")
        sd = state.get("state_dict", state)
        new_sd = {}
        for k, v in sd.items():
            if k.startswith("module."):
                k = k[len("module."):]
            new_sd[k] = v
        model.load_state_dict(new_sd, strict=False)
        return model

def resolve_target_layers(model: nn.Module, model_name: str) -> List[nn.Module]:
    name = model_name.lower()
    if name.startswith("efficientnet"):
        return [model.conv_head]
    if name.startswith("resnet"):
        return [model.layer4[-1].conv3 if hasattr(model.layer4[-1], "conv3") else model.layer4[-1].conv2]
    if name.startswith("convnext"):
        last_dw, last_conv = None, None
        for m in reversed(list(model.modules())):
            if isinstance(m, nn.Conv2d):
                last_conv = last_conv or m
                if m.groups == m.out_channels:
                    last_dw = last_dw or m
        return [last_dw or last_conv]
    # fallback
    for m in reversed(list(model.modules())):
        if isinstance(m, nn.Conv2d):
            return [m]
    raise ValueError(f"Target layer not found for {model_name}")

def build_cam(cam_method: str, model: nn.Module, target_layers: List[nn.Module], use_cuda: bool):
    cm = cam_method.lower()
    if cm == "gradcam":
        return GradCAM(model=model, target_layers=target_layers)
    if cm in ("gradcampp", "gradcam++"):
        return GradCAMPlusPlus(model=model, target_layers=target_layers)
    if cm == "eigen":
        return EigenCAM(model=model, target_layers=target_layers)
    if cm == "hires":
        return HiResCAM(model=model, target_layers=target_layers)
    raise ValueError(f"Unknown cam method: {cam_method}")

# =============================
# Dataset (image + GT mask)
# =============================
class UCLMWithMask(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, imgsz: int, mean, std, root: Path, label_col: str):
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root = root
        self.img_dir = f"images_{imgsz}"
        self.mask_dir = f"masks_{imgsz}"
        self.t = T.Compose([
            T.Resize((imgsz, imgsz), interpolation=Image.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        self.label_col = label_col

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        _id = str(r["id"])
        img_p = self.root / r["split"] / self.img_dir / f"{_id}.png"
        msk_p = self.root / r["split"] / self.mask_dir / f"{_id}.png"
        img = Image.open(img_p).convert("RGB")
        x = self.t(img)
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gt = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if gt is None:
            raise FileNotFoundError(f"GT mask missing: {msk_p}")
        gt = (gt > 127).astype(np.uint8)  # 0/1
        # <<< NEW (clswise): GT 라벨도 반환
        gt_label = str(r[self.label_col]).strip().lower()
        return x, _id, bgr, gt, gt_label  # ← label 추가

# =============================
# Metrics
# =============================
def dice_iou(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    pred = pred.astype(bool); gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    u = np.logical_or(pred, gt).sum()
    d = (2*inter) / (pred.sum() + gt.sum() + 1e-8)
    i = inter / (u + 1e-8)
    return float(d), float(i)

def _boundary(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    er = cv2.erode((mask*255).astype(np.uint8), k)
    bd = ((mask*255).astype(np.uint8) - er) > 0
    return bd.astype(np.uint8)

def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: int = 2) -> Tuple[float, float, float]:
    pb = _boundary(pred)
    gb = _boundary(gt)
    if pb.sum()==0 and gb.sum()==0:
        return 1.0, 1.0, 1.0
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*tol+1, 2*tol+1))
    pb_d = cv2.dilate(pb, se)
    gb_d = cv2.dilate(gb, se)
    tp_p = (pb & gb_d).sum()
    tp_g = (gb & pb_d).sum()
    prec = tp_p / max(pb.sum(), 1)
    rec  = tp_g / max(gb.sum(), 1)
    f1 = 0.0 if (prec+rec)==0 else 2*prec*rec/(prec+rec)
    return float(f1), float(prec), float(rec)

def peak_in_gt(cam01: np.ndarray, gt: np.ndarray) -> int:
    y, x = np.unravel_index(np.argmax(cam01), cam01.shape)
    return int(gt[y, x] > 0)

# =============================
# Binarization & postproc
# =============================
def binarize_otsu(cam01: np.ndarray) -> np.ndarray:
    u8 = (np.clip(cam01, 0, 1) * 255).astype(np.uint8)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (bw > 0).astype(np.uint8)

def binarize_topk(cam01: np.ndarray, k: float = 0.2) -> np.ndarray:
    thr = np.quantile(cam01, 1.0 - k)
    bw = (cam01 >= thr).astype(np.uint8)
    return bw

def postprocess_mask(bw01: np.ndarray, morph_k: int = 3, min_area: int = 32, keep_max_cc: bool = True) -> np.ndarray:
    bw = (bw01 > 0).astype(np.uint8) * 255
    if morph_k and morph_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    num, labels, stats, _ = cv2.connectedComponentsWithStats((bw>0).astype(np.uint8), connectivity=8)
    keep = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            keep.append(i)
    if not keep:
        return np.zeros_like(bw01, dtype=np.uint8)
    if keep_max_cc:
        areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in keep]
        best = max(areas, key=lambda x: x[1])[0]
        out = (labels == best).astype(np.uint8)
        return out
    out = np.isin(labels, keep).astype(np.uint8)
    return out

# =============================
# Overlay util
# =============================
def overlay_cam_bgr(base_bgr, cam01: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    base_bgr = _to_bgr_u8(base_bgr)  # ← 텐서/넘파이 모두 안전 변환
    img_rgb = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    from pytorch_grad_cam.utils.image import show_cam_on_image
    cam_rgb = show_cam_on_image(img_rgb, np.clip(cam01, 0, 1), use_rgb=True)
    cam_bgr = cv2.cvtColor(cam_rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(base_bgr, 1 - alpha, cam_bgr, alpha, 0)

def _to_bgr_u8(img) -> np.ndarray:
    """Accept torch.Tensor or np.ndarray and return uint8 BGR (H,W,3)."""
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
        # 허용 형태: (H,W,3) 또는 (3,H,W)
        if t.ndim == 3 and t.shape[0] in (1, 3):   # (C,H,W) -> (H,W,C)
            t = t.permute(1, 2, 0)
        arr = t.numpy()
        # float [0,1] 혹은 다른 dtype 처리
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255)
            # [0,1] 범위일 가능성 → 255 스케일
            if arr.max() <= 1.0:
                arr = arr * 255.0
            arr = arr.astype(np.uint8)
        # RGB 텐서였을 확률 높음 → BGR로 뒤집기
        if arr.shape[-1] == 3:
            arr = arr[..., ::-1]
        elif arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        return arr

    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255)
            if arr.max() <= 1.0:
                arr = arr * 255.0
            arr = arr.astype(np.uint8)
        # 넘파이가 이미 BGR이라고 가정(우리 Dataset에서 그렇게 만듦)
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return arr

    raise TypeError(f"Unsupported image type: {type(img)}")

# =============================
# Eval core (class-wise aggregation)
# =============================
def run_eval(cam_method: str, ds_val: Dataset, ds_test: Dataset, model: nn.Module,
             device: torch.device, classes: List[str]) -> Dict[str, float]:
    model.eval()
    target_layers = resolve_target_layers(model, CFG.model_name)
    cam_obj = build_cam(cam_method, model, target_layers, use_cuda=(device.type=="cuda"))

    # ---------- choose binarizer on VAL ----------
    bin_opts = [{"name": "otsu", "dice": []}, {"name": "topk", "dice": []}]
    dl_val = DataLoader(ds_val, batch_size=CFG.batch_size, shuffle=False,
                        num_workers=CFG.num_workers, pin_memory=True)

    for x, ids, bgr, gt, gt_lab in dl_val:  # label은 안 써도 OK
        x = x.to(device, non_blocking=True)
        with torch.no_grad():
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        cams = cam_obj(input_tensor=x, targets=None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        for cam01, g in zip(cams, gt.numpy()):
            H, W = g.shape[:2]
            cam_r = cv2.resize(cam01, (W, H), interpolation=cv2.INTER_CUBIC)
            bw_otsu = postprocess_mask(binarize_otsu(cam_r), CFG.morph_k, CFG.min_area, True)
            bw_topk = postprocess_mask(binarize_topk(cam_r, CFG.topk), CFG.morph_k, CFG.min_area, True)
            d1, _ = dice_iou(bw_otsu, g); d2, _ = dice_iou(bw_topk, g)
            bin_opts[0]["dice"].append(d1); bin_opts[1]["dice"].append(d2)

    mean_otsu = float(np.mean(bin_opts[0]["dice"])) if bin_opts[0]["dice"] else 0.0
    mean_topk = float(np.mean(bin_opts[1]["dice"])) if bin_opts[1]["dice"] else 0.0
    chosen = "otsu" if mean_otsu >= mean_topk else "topk"

    # ---------- TEST with chosen binarizer ----------
    metrics = {"Dice": [], "IoU": [], "BF1": [], "PeakInGT": [], "LatencyMS": [], "VRAMGB": []}

    # <<< NEW (clswise): 클래스별 버킷
    cls_names = [c.strip().lower() for c in classes]
    metrics_by = {
        c: {"Dice": [], "IoU": [], "BF1": [], "PeakInGT": [], "count": 0}
        for c in cls_names
    }

    dl_test = DataLoader(ds_test, batch_size=CFG.batch_size, shuffle=False,
                         num_workers=CFG.num_workers, pin_memory=True)

    # overlay save dir
    if CFG.save_overlays:
        save_dir = CFG.out_dir / f"{CFG.model_name}/overlays" / cam_method / CFG.split_test
        mask_dir = CFG.out_dir / f"{CFG.model_name}/masks" / cam_method / CFG.split_test
        save_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

    # bbox CSV 저장 준비
    bbox_dir = CFG.out_dir / f"{CFG.model_name}/bboxes" / cam_method / CFG.split_test
    bbox_dir.mkdir(parents=True, exist_ok=True)
    bbox_rows = []  # 나중에 한 번에 CSV로 저장

    for x, ids, bgr, gt, gt_lab in tqdm(dl_test, desc=f"[{cam_method}] test"):
        x = x.to(device, non_blocking=True)
        with torch.no_grad():
            logits = model(x)
        pred_idx = logits.argmax(dim=1).cpu().numpy()
        pred_labels = [classes[i].lower() for i in pred_idx]

        # measure CAM-only segment
        if device.type == "cuda":
            torch.cuda.synchronize()
            mem0 = torch.cuda.memory_allocated(device)
        t0 = time.perf_counter()
        cams = cam_obj(input_tensor=x, targets=None)
        if device.type == "cuda":
            torch.cuda.synchronize()
            mem1 = torch.cuda.memory_allocated(device)
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000.0
        vram_gb = ((mem1 - mem0) / (1024**3)) if device.type == "cuda" else 0.0

        for cam01, g, _id, base_bgr, pred_lab, glab in zip(cams, gt.numpy(), ids, bgr, pred_labels, gt_lab):
            H, W = g.shape[:2]
            cam_r = cv2.resize(cam01, (W, H), interpolation=cv2.INTER_CUBIC)

            # overlays only if predicted benign/malignant (기존 유지)
            if CFG.save_overlays and pred_lab in CFG.allowed_overlay_labels:
                overlay = overlay_cam_bgr(base_bgr, cam_r, alpha=0.35)
                cv2.imwrite(str(save_dir / f"{_id}.jpg"), overlay)
                
            else:
                continue

            if chosen == "otsu":
                bw = postprocess_mask(binarize_otsu(cam_r), CFG.morph_k, CFG.min_area, True)
            else:
                bw = postprocess_mask(binarize_topk(cam_r, CFG.topk), CFG.morph_k, CFG.min_area, True)


            cv2.imwrite(str(mask_dir / f"{_id}.png"), bw)
            # <<< NEW: bbox export (가장 큰 CC 기준)
            if bw.max() > 0:
                ys, xs = np.where(bw > 0)
                x1, y1 = int(xs.min()), int(ys.min())
                x2, y2 = int(xs.max()), int(ys.max())
                # 살짝 패딩(5%)
                pad = 0.05
                pw, ph = int((x2 - x1 + 1) * pad), int((y2 - y1 + 1) * pad)
                x1p = max(0, x1 - pw); y1p = max(0, y1 - ph)
                x2p = min(W - 1, x2 + pw); y2p = min(H - 1, y2 + ph)
                bbox_rows.append({
                    "id": str(_id),
                    "x1": x1p, "y1": y1p, "x2": x2p, "y2": y2p,
                    "W": W, "H": H
                })
            else:
                # 빈 마스크 → bbox 없음
                bbox_rows.append({
                    "id": str(_id),
                    "x1": -1, "y1": -1, "x2": -1, "y2": -1,
                    "W": W, "H": H
                })

            d, iou = dice_iou(bw, g)
            bf1, _, _ = boundary_f1(bw, g, tol=CFG.boundary_tol)
            peak = peak_in_gt(cam_r, g)

            # overall
            metrics["Dice"].append(d)
            metrics["IoU"].append(iou)
            metrics["BF1"].append(bf1)
            metrics["PeakInGT"].append(peak)
            metrics["LatencyMS"].append(latency_ms)
            metrics["VRAMGB"].append(vram_gb)

            # <<< NEW (clswise): GT 라벨 기준으로 집계
            gl = str(glab).strip().lower()
            if gl in metrics_by:
                metrics_by[gl]["Dice"].append(d)
                metrics_by[gl]["IoU"].append(iou)
                metrics_by[gl]["BF1"].append(bf1)
                metrics_by[gl]["PeakInGT"].append(peak)
                metrics_by[gl]["count"] += 1

    # <<< bbox CSV 저장
    if bbox_rows:
        pd.DataFrame(bbox_rows).to_csv(bbox_dir / "bboxes.csv", index=False)

    # overall summary
    out = {
        "cam_method": cam_method,
        "binarizer": chosen,
        "val_mean_dice_otsu": mean_otsu,
        "val_mean_dice_topk": mean_topk,
        "test_Dice_mean": float(np.mean(metrics["Dice"])) if metrics["Dice"] else 0.0,
        "test_IoU_mean": float(np.mean(metrics["IoU"])) if metrics["IoU"] else 0.0,
        "test_BF1_mean": float(np.mean(metrics["BF1"])) if metrics["BF1"] else 0.0,
        "test_PeakInGT_rate": float(np.mean(metrics["PeakInGT"])) if metrics["PeakInGT"] else 0.0,
        "test_LatencyMS_mean": float(np.mean(metrics["LatencyMS"])) if metrics["LatencyMS"] else 0.0,
        "test_VRAMGB_mean": float(np.mean(metrics["VRAMGB"])) if metrics["VRAMGB"] else 0.0,
    }

    # <<< NEW (clswise): 클래스별 평균/샘플수 추가 (컬럼명에 접미사 붙여서 반환)
    for c in cls_names:
        m = metrics_by[c]
        out[f"Dice_{c}_mean"] = float(np.mean(m["Dice"])) if m["Dice"] else 0.0
        out[f"IoU_{c}_mean"] = float(np.mean(m["IoU"])) if m["IoU"] else 0.0
        out[f"BF1_{c}_mean"] = float(np.mean(m["BF1"])) if m["BF1"] else 0.0
        out[f"PeakInGT_{c}_rate"] = float(np.mean(m["PeakInGT"])) if m["PeakInGT"] else 0.0
        out[f"Count_{c}"] = int(m["count"])

    return out

# =============================
# Main
# =============================
def main():
    CFG.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(CFG.device)

    # manifest & classes
    df = pd.read_csv(CFG.manifest)
    if CFG.label_col in df.columns:
        df[CFG.label_col] = df[CFG.label_col].astype(str).str.strip().str.capitalize()
    else:
        assert "label" in df.columns, "manifest must include Label or label"
        CFG.label_col = "label"
        df[CFG.label_col] = df[CFG.label_col].astype(str).str.strip().str.capitalize()

    classes = sorted(df[CFG.label_col].unique().tolist())
    print("Classes:", classes)
    assert len(classes) == CFG.num_classes, f"num_classes mismatch: {len(classes)} vs {CFG.num_classes}"

    # datasets
    ds_val  = UCLMWithMask(df, CFG.split_val, CFG.imgsz, CFG.mean, CFG.std, CFG.root, CFG.label_col)
    ds_test = UCLMWithMask(df, CFG.split_test, CFG.imgsz, CFG.mean, CFG.std, CFG.root, CFG.label_col)

    # model
    model = ClassifierFactory.create(CFG.model_name, CFG.num_classes)
    model = ClassifierFactory.load_ckpt(model, CFG.checkpoint)
    model.to(device).eval()

    results = []
    for method in CFG.cam_methods:
        out = run_eval(method, ds_val, ds_test, model, device, classes)
        results.append(out)
        print(out)

    # 결과 저장
    df_res = pd.DataFrame(results)
    out_csv = CFG.out_dir / f"cam_eval_{CFG.model_name}_sz{CFG.imgsz}.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved summary → {out_csv}\n")
    # 보기 좋게 소수점 포맷
    print(df_res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

if __name__ == "__main__":
    main()
