# train_effb0_classifier.py
# EfficientNet-B0 classifier for BUS images (512X512) with ImageNet normalization
# Requires: pip install torch torchvision timm scikit-learn tqdm

import torch
import random
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

from dataclasses import asdict

from PIL import Image

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

import timm
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score
)
from tqdm import tqdm

# =========================
# Reproducibility
# =========================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =========================
# Config
# =========================
class CFG:
    seed = 42
    manifest_csv = "../../dataset/manifest.csv"
    root = Path("../../dataset/")            # expects ./dataset/{split}/images_512/{id}.png
    img_size = 512
    img_dirname = f"images_{img_size}"

    batch_size = 16
    num_workers = 4
    epochs = 80
    lr = 2e-4
    weight_decay = 1e-4
    model_name = "efficientnet_b3"
    pretrained = True
    grad_accum = 1
    amp = True                          # mixed precision
    label_smoothing = 0.1
    ema_decay = 0.999
    use_ema = False
    max_grad_norm = 1.0
    warmup_epochs = 5
    early_stop_patience = 10
    tta = True
    save_logits = True

    out_dir = Path(f"./{model_name}/checkpoints")
    run_dir = Path(f"./{model_name}/runs")

    # ImageNet normalization (EfficientNet pretrained default)
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    # LLRD (layer-wise lr decay)
    use_llrd: bool = False
    llrd_decay: float = 0.75          # lr multiplier per lower stage
    llrd_backbone_lr: float = 2e-4
    llrd_head_lr: float = 3e-4

    # augmentation knobs
    rotate_deg: float = 7.0
    trans_ratio: float = 0.02
    scale_min: float = 0.98
    scale_max: float = 1.02
    erase_p: float = 0.25

    ensemble_enable: bool = False
    ensemble_models: List[Dict] = [
        # 예시)
        {"model_name": "convnext_xlarge", "ckpt_path": "./convnext_xlarge/checkpoints/best.pt", "tta": True},
        # {"model_name": "swin_large_patch4_window12_384", "ckpt_path": "./swin_l/checkpoints/best.pt", "tta": True},
        # {"model_name": "vit_large_patch14_dinov2", "ckpt_path": "./vit_l_dino/checkpoints/best.pt", "tta": True},
    ]

    # Eval/bench
    malignant_name: str = "Malignant"  # manifest 라벨 기준 대소문자 주의
    ece_bins: int = 15
    n_bootstrap: int = 2000
    bench_warmup: int = 10
    bench_iters: int = 100
    bench_bs: int = 1

# =========================
# Dataset & Transforms
# =========================
# 위쪽 import 근처에 추가
from torchvision.transforms import InterpolationMode as IM

def build_transforms(cfg: CFG, train: bool=True):
    base = [
        T.Resize((cfg.img_size, cfg.img_size), interpolation=IM.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=cfg.mean, std=cfg.std),
    ]
    if train:
        # 순서 중요: 기하학적 증강(PIL) -> ToTensor/Normalize -> RandomErasing(Tensor 전용)
        aug_geom = [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(
                degrees=cfg.rotate_deg,
                translate=(cfg.trans_ratio, cfg.trans_ratio),
                scale=(cfg.scale_min, cfg.scale_max),
                shear=0.0,
            ),
        ]
        # RandomErasing는 Tensor에서만 동작
        return T.Compose(aug_geom + base + [T.RandomErasing(p=cfg.erase_p, value='random')])
    else:
        return T.Compose(base)
    
class BusUclmDataset(Dataset):
    def __init__(self, df: pd.DataFrame, split: str, label2idx: Dict[str, int], cfg: CFG, transforms=None):
        df = df.copy()
        df["label"] = df["label"].astype(str).str.strip().str.capitalize()
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split
        self.label2idx = label2idx
        self.cfg = cfg
        self.transforms = transforms if transforms is not None else build_transforms(cfg, train=(split=="train"))

        self.img_dirname = cfg.img_dirname if cfg.img_dirname else f"images_{cfg.img_size}"

    def __len__(self):
        return len(self.df)

    def _id_to_path(self, _id: str) -> Path:
        return Path(self.cfg.root) / self.split / self.img_dirname / f"{_id}.png"

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        _id = row["id"]
        y = self.label2idx[row["label"]]

        img_path = self._id_to_path(_id)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        img = Image.open(img_path)
        if img.mode != "RGB":
            img = img.convert("RGB")

        x = self.transforms(img)
        return x, y, _id

# =========================
# Utils
# =========================
def build_class_weights(df: pd.DataFrame, label2idx: dict):
    # split 상관없이 전체 빈도로 가중치 설정 (or train split 만으로 설정하려면 df[df.split=="train"])
    counts = df[df["split"]=="train"]["label"].value_counts()

    # 빈도 낮을수록 더 큰 가중치
    weights = []
    for label, idx in label2idx.items():
        freq = counts.get(label, 0)
        w = 1.0 / max(freq, 1)
        weights.append(w)

    weights = np.array(weights, dtype=np.float32)
    weights = weights / weights.sum() * len(weights)
    return torch.tensor(weights, dtype=torch.float32)

class EMA:
    """Simple Exponential Moving Average of model parameters."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.data.clone()

    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert name in self.shadow
                new_avg = (1.0 - self.decay) * p.data + self.decay * self.shadow[name]
                self.shadow[name] = new_avg.clone()

    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.backup[name] = p.data.clone()
                p.data = self.shadow[name].clone()

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad and name in self.backup:
                p.data = self.backup[name].clone()
        self.backup = {}

def get_param_groups_llrd(model: nn.Module, base_lr_backbone: float, lr_head: float, decay: float) -> List[Dict]:
    """
    Generic-ish LLRD:
    - Split params into stages by name depth (works reasonably for convnext/swin/vit/effnet in timm).
    - Deeper layers (closer to head) get larger lr; early layers smaller.
    """
    # Collect named params
    layers: List[Tuple[str, nn.Parameter]] = [(n,p) for n, p in model.named_parameters() if p.requires_grad]
    # Heuristic stage extraction: split by '.' depth
    def stage_id(name: str) -> int:
        #later blocks often have larger numeric indices; we reverse for decay application
        tokens = name.split(".")
        # pull numeric tokens to estimate depth/order
        nums = [int(t) for t in tokens if t.isdigit()]
        return max(nums) if nums else 0
    
    # seperate head params (classifier) by common head names in timm
    head_names = ["head", "fc", "classifier", "cls_head"]
    head_params = [p for n, p in layers if any(hn in n for hn in head_names)]
    backbone = [(n, p) for n, p in layers if all(hn not in n for hn in head_names)]

    # group backbone by stage id
    from collections import defaultdict
    stage_map = defaultdict(list)
    for n, p in backbone:
        stage_map[stage_id(n)].append(p)

    stages = sorted(stage_map.keys())  # early -> late
    num_stages = len(stages) if len(stages) > 0 else 1

    groups = []
    for i, s in enumerate(stages):
        # early stage -> deeper decay
        scale = decay ** (num_stages - 1 - i)
        groups.append({"params": stage_map[s], "lr": base_lr_backbone * scale, "weight_decay": 1e-4})

    if len(head_params) > 0:
        groups.append({"params": head_params, "lr": lr_head, "weight_decay": 1e-4})

    return groups

@torch.no_grad()
def predict_with_tta(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """TTA: identity + hflip (softmax-avg of logits)"""
    logits_list = []
    logits_list.append(model(x))
    x_flip = torch.flip(x, dims=[3])  # horizontal flip (N,C,H,W), flip width
    logits_list.append(model(x_flip))
    logits = torch.stack(logits_list, dim=0).mean(0)
    return logits

def evaluate(model, loader, device, use_tta: bool=False, return_probs: bool=False):
    model.eval()
    all_preds, all_targets, all_ids = [], [], []
    all_probs = [] if return_probs else None
    correct, total = 0, 0
    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for x, y, ids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = predict_with_tta(model, x) if use_tta else model(x)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_ids.extend(ids)

            if return_probs:
                prob = softmax(logits).cpu().numpy()
                all_probs.append(prob)

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    acc = correct / max(total, 1)
    if return_probs:
        all_probs = np.concatenate(all_probs, axis=0)
    return acc, all_targets, all_preds, all_ids, all_probs

class EarlyStopping:
    def __init__(self, patience=10, mode="max"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.num_bad = 0
        self.stop = False

    def step(self, val):
        if self.best is None:
            self.best = val
            self.num_bad = 0
            return True
        improve = (val > self.best) if self.mode == "max" else (val < self.best)
        if improve:
            self.best = val
            self.num_bad = 0
            return True
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.stop = True
            return False
        
# =========================
# Metrics (AUC/F1/ECE/Thresholding/Bootstrap)
# =========================
def macro_auc_ovr(y_true: np.ndarray, probs: np.ndarray) -> float:
    # one-vs-rest macro
    return roc_auc_score(y_true, probs, multi_class="ovr", average="macro")

def malignant_auc_ovr(y_true: np.ndarray, probs: np.ndarray, classes: List[str], malignant_name: str) -> float:
    m_idx = classes.index(malignant_name)
    y_bin = (y_true == m_idx).astype(int)
    return roc_auc_score(y_bin, probs[:, m_idx])

def pick_threshold_at_spec(val_true: np.ndarray, val_probs: np.ndarray, classes: List[str], malignant_name: str, target_spec=0.90) -> float:
    """Choose prob threshold on val to achieve specificity>=target_spec (closest, higher spec preferred)."""
    m_idx = classes.index(malignant_name)
    y_bin = (val_true == m_idx).astype(int)
    fpr, tpr, thr = roc_curve(y_bin, val_probs[:, m_idx])
    spec = 1.0 - fpr
    # candidates with spec>=target; if none, pick the one with highest spec
    mask = spec >= target_spec
    if mask.any():
        # among feasible, pick with max TPR (or min |spec-target|)
        cand = np.where(mask)[0]
        # prioritize closest to target, then higher TPR
        order = np.lexsort((-tpr[cand], np.abs(spec[cand]-target_spec)))
        th = thr[cand][order[0]]
    else:
        # fallback: pick highest specificity (smallest fpr)
        best = np.argmax(spec)
        th = thr[best]
    return float(th)

def sensitivity_at_threshold(y_true: np.ndarray, probs: np.ndarray, classes: List[str], malignant_name: str, thr: float) -> float:
    m_idx = classes.index(malignant_name)
    y_bin = (y_true == m_idx).astype(int)
    y_hat = (probs[:, m_idx] >= thr).astype(int)
    tp = ((y_hat==1) & (y_bin==1)).sum()
    fn = ((y_hat==0) & (y_bin==1)).sum()
    return tp / max(tp+fn, 1)

def macro_f1(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_pred = probs.argmax(1)
    return f1_score(y_true, y_pred, average="macro")

def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int=15) -> float:
    """ECE with max-prob / predicted class; 15-bin reliability by default."""
    conf = probs.max(axis=1)
    y_pred = probs.argmax(axis=1)
    acc = (y_pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins+1)
    ece = 0.0
    N = len(y_true)
    for b in range(n_bins):
        m = (conf > bins[b]) & (conf <= bins[b+1] if b < n_bins-1 else conf <= bins[b+1])
        if m.any():
            ece += (m.sum()/N) * np.abs(acc[m].mean() - conf[m].mean())
    return float(ece)

def bootstrap_ci(fn, y_true: np.ndarray, probs: np.ndarray, classes: List[str], malignant_name: str=None, n=2000, seed=42):
    """Generic percentile CI for a metric function 'fn'."""
    rng = np.random.default_rng(seed)
    N = len(y_true); vals = []
    idx_all = np.arange(N)
    for _ in range(n):
        idx = rng.choice(idx_all, size=N, replace=True)
        yt = y_true[idx]; pr = probs[idx]
        if malignant_name is None:
            vals.append(fn(yt, pr))
        else:
            vals.append(fn(yt, pr, classes, malignant_name))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(np.mean(vals)), float(lo), float(hi)

# =========================
# Latency / VRAM bench
# =========================
@torch.no_grad()
def benchmark_latency_vram(model: nn.Module, device, sample: torch.Tensor, warmup=10, iters=100) -> Tuple[float, float]:
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # warmup
    for _ in range(warmup):
        _ = model(sample)
        if device.type == "cuda": torch.cuda.synchronize()
    # timed
    start = time.perf_counter()
    for _ in range(iters):
        _ = model(sample)
        if device.type == "cuda": torch.cuda.synchronize()
    end = time.perf_counter()
    ms = (end - start) * 1000.0 / iters
    vram_gb = 0.0
    if device.type == "cuda":
        vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    return float(ms), float(vram_gb)

# =========================
# Main
# =========================
def main():
    cfg = CFG()
    set_seed(cfg.seed)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)

    # ---- load manifest ----
    df = pd.read_csv(cfg.manifest_csv)
    df["label"] = df["label"].astype(str).str.strip().str.capitalize()

    assert set(df["split"].unique()) <= {"train", "val", "test"}, "split must be train/val/test"

    classes = sorted(df["label"].unique().tolist())
    label2idx = {c: i for i, c in enumerate(classes)}
    idx2label = {i: c for c, i in label2idx.items()}
    num_classes=  len(classes)
    print("Classes: ", classes)
    print("Classes number: ", num_classes)

    # class weights
    class_weights = build_class_weights(df, label2idx)

    # datasets / dataloader
    ds_train = BusUclmDataset(df, split="train", label2idx=label2idx, cfg=cfg, transforms=build_transforms(cfg, True))
    ds_val = BusUclmDataset(df, split="val", label2idx=label2idx, cfg=cfg, transforms=build_transforms(cfg, False))
    ds_test = BusUclmDataset(df, split="test", label2idx=label2idx, cfg=cfg, transforms=build_transforms(cfg, False))

    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, pin_memory=True, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True)
    dl_test = DataLoader(ds_test, batch_size=cfg.batch_size, shuffle=False,
                         num_workers=cfg.num_workers, pin_memory=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(cfg.model_name, pretrained=cfg.pretrained, num_classes=num_classes)
    model.to(device)

    # loss / opt / sched
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=cfg.label_smoothing)

    if cfg.use_llrd:
        param_groups = get_param_groups_llrd(
            model, base_lr_backbone=cfg.llrd_backbone_lr, lr_head=cfg.llrd_head_lr, decay=cfg.llrd_decay
        )
        optimizer = optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Warmup (Linear) + Cosine
    total_epochs = cfg.epochs
    warmup_epochs = max(0, cfg.warmup_epochs)
    main_epochs = max(1, total_epochs - warmup_epochs)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs) if warmup_epochs > 0 else None
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=main_epochs)
    if warmup is not None:
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
    else:
        scheduler = cosine

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)
    ema = EMA(model, decay=cfg.ema_decay) if cfg.use_ema else None
    early = EarlyStopping(patience=cfg.early_stop_patience, mode="max")

    best_val_acc = 0.0
    best_path = cfg.out_dir / "best.pt"

    # ---- train loop ----
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss, seen = 0.0, 0

        pbar = tqdm(dl_train, desc=f"Epoch {epoch}/{cfg.epochs}")
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y, _) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=cfg.amp):
                logits = model(x)
                loss = criterion(logits, y) / cfg.grad_accum

            scaler.scale(loss).backward()

            if cfg.max_grad_norm is not None and (step + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

            if (step + 1) % cfg.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            epoch_loss += loss.item() * x.size(0)
            seen += x.size(0)
            global_step += 1
            pbar.set_postfix(loss=f"{(epoch_loss/max(seen,1)):.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()

        # ---- validation ----
        val_acc, y_true, y_pred, _, _ = evaluate(model, dl_val, device)
        print(f"[Epoch {epoch}] val_acc={val_acc:.4f}")

        # best
        if ema is not None:
            ema.apply_shadow(model)
        val_acc, y_true, y_pred, _, _ = evaluate(model, dl_val, device, use_tta=False, return_probs=False)
        if ema is not None:
            ema.restore(model)

        print(f"[Epoch {epoch}] val_acc={val_acc:.4f}")
        improved = early.step(val_acc)
        if improved:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "label2idx": label2idx,
                    # "cfg": asdict(cfg),
                },
                best_path,
            )
            print(f"  ✅ Best updated: {best_val_acc:.4f} → saved to {best_path}")

        if early.stop:
            print(f"Early stopping triggered at epoch {epoch}. Best val_acc={best_val_acc:.4f}")
            break

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "label2idx": label2idx,
                },
                best_path,
            )
            print(f"  ✅ Best updated: {best_val_acc:.4f} → saved to {best_path}")
    

    # ---- load best & test (EMA shadow for test too) ----
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    if cfg.tta and cfg.use_ema and ema is not None:
        ema.apply_shadow(model)
    test_acc, y_true, y_pred, ids, probs = evaluate(model, dl_test, device, use_tta=cfg.tta, return_probs=True)
    if cfg.tta and cfg.use_ema and ema is not None:
        ema.restore(model)

    print(f"[Test] acc={test_acc:.4f}")

    # ---- load best & full evaluation ----
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    # probs on val for threshold selection
    _, val_true, _, _, val_probs = evaluate(model, dl_val, device, use_tta=False, return_probs=True)
    # probs on test (respect TTA flag)
    _, test_true, test_pred, test_ids, test_probs = evaluate(model, dl_test, device, use_tta=cfg.tta, return_probs=True)

    # ---- metrics
    macro_auc = macro_auc_ovr(test_true, test_probs)
    mal_auc   = malignant_auc_ovr(test_true, test_probs, classes, cfg.malignant_name)

    # threshold fixed on validation at Spec=0.90
    thr_spec90 = pick_threshold_at_spec(val_true, val_probs, classes, cfg.malignant_name, target_spec=0.90)
    sens_at_spec90 = sensitivity_at_threshold(test_true, test_probs, classes, cfg.malignant_name, thr_spec90)

    macro_f1_val = macro_f1(test_true, test_probs)
    ece_val = expected_calibration_error(test_true, test_probs, n_bins=cfg.ece_bins)

    # bootstrap CIs
    macro_auc_mean, macro_auc_lo, macro_auc_hi = bootstrap_ci(macro_auc_ovr, test_true, test_probs, classes, None, n=cfg.n_bootstrap, seed=cfg.seed)
    mal_auc_mean,   mal_auc_lo,   mal_auc_hi   = bootstrap_ci(malignant_auc_ovr, test_true, test_probs, classes, cfg.malignant_name, n=cfg.n_bootstrap, seed=cfg.seed)

    # latency / VRAM (bs=1)
    # take one real test sample to avoid synthetic bias
    sample_x, _, _ = next(iter(DataLoader(ds_test, batch_size=cfg.bench_bs, shuffle=False, num_workers=0)))
    sample_x = sample_x.to(device, non_blocking=True)
    ms, vram = benchmark_latency_vram(model, device, sample_x, warmup=cfg.bench_warmup, iters=cfg.bench_iters)

    # ---- classification report / confmat (hard preds by argmax)
    idx2label = {i: c for c, i in label2idx.items()}
    report = classification_report(test_true, test_pred, target_names=[idx2label[i] for i in range(len(idx2label))])
    cm = confusion_matrix(test_true, test_pred).tolist()

    # ---- save artifacts
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics = {
        "model_name": cfg.model_name,
        "img_size": cfg.img_size,
        "best_val_acc": float(best_val_acc),
        "macro_auc": float(macro_auc),
        "macro_auc_ci95": [macro_auc_lo, macro_auc_hi],
        "malignant_auc": float(mal_auc),
        "malignant_auc_ci95": [mal_auc_lo, mal_auc_hi],
        "sens_at_spec0.90_malignant": float(sens_at_spec90),
        "spec_target": 0.90,
        "val_fixed_threshold": float(thr_spec90),
        "macro_f1": float(macro_f1_val),
        "ece_15bin": float(ece_val),
        "latency_ms_bs1": float(ms),
        "peak_vram_gb_bs1": float(vram),
        "test_classes": classes,
        "classification_report": report,
        "confusion_matrix": cm,
    }
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    out_json = cfg.run_dir / f"metrics_{run_stamp}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics → {out_json}")

    """여러 체크포인트를 로드해 확률 평균 앙상블"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    softmax = nn.Softmax(dim=1)
    probs_list, ids_ref, ytrue_ref = [], None, None

    for i, item in enumerate(cfg.ensemble_models, 1):
        mname = item["model_name"]; ckpt_path = Path(item["ckpt_path"]); use_tta = bool(item.get("tta", True))
        print(f"[Ensemble {i}] Loading {mname} from {ckpt_path}")
        model = timm.create_model(mname, pretrained=False, num_classes=len(classes)).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        acc, y_true, y_pred, ids, probs = evaluate(model, dl_test, device, use_tta=use_tta, return_probs=True)
        print(f"  -> single acc={acc:.4f}")
        probs_list.append(probs)
        if ids_ref is None:
            ids_ref, ytrue_ref = ids, y_true
        else:
            # 안전하게 동일 순서인지 확인
            assert ids_ref == ids, "Test ID ordering mismatch across models; align before ensembling."

    # 평균
    avg_probs = np.mean(probs_list, axis=0)
    y_pred_ens = avg_probs.argmax(axis=1)
    acc_ens = (y_pred_ens == np.array(ytrue_ref)).mean()
    print(f"[Ensemble] acc={acc_ens:.4f}")

    # 리포트 저장
    prefix = "ensemble"
    cm = confusion_matrix(ytrue_ref, y_pred_ens).tolist()
    run_dir = Path("./ensemble/runs"); run_dir.mkdir(parents=True, exist_ok=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=classes)
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = run_dir / f"{prefix}_metrics_{run_stamp}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_acc": float(test_acc),
                "classes": classes,
                "classification_report": report,
                "confusion_matrix": cm,
            },
            f, ensure_ascii=False, indent=2,
        )
    print(f"Saved report → {out_json}")

    # 앙상블 확률 CSV (선택)
    if cfg.save_logits:
        idx2label = {i: c for c, i in label2idx.items()}
        prob_cols = [f"prob_{idx2label[j]}" for j in range(avg_probs.shape[1])]
        prob_df = pd.DataFrame(avg_probs, columns=prob_cols)
        prob_df.insert(0, "id", ids_ref)
        prob_df.insert(1, "true_idx", ytrue_ref)
        prob_df.insert(2, "pred_idx", y_pred_ens)
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prob_csv = run_dir / f"ensemble_probs_test_{run_stamp}.csv"
        prob_df.to_csv(prob_csv, index=False)
        print(f"Saved ensemble probabilities → {prob_csv}")

    # (Optional) misclassification dump
    errs = [(i, int(t), int(p)) for i, t, p in zip(ids, y_true, y_pred) if t != p]
    if errs:
        err_csv = cfg.run_dir / f"errors_{run_stamp}.csv"
        pd.DataFrame(errs, columns=["id", "true_idx", "pred_idx"]).to_csv(err_csv, index=False)
        print(f"Saved misclassified IDs → {err_csv}")

    # (Optional) per-sample probability dump for ensemble (C안 대비)
    if cfg.save_logits and probs is not None:
        prob_cols = [f"prob_{idx2label[j]}" for j in range(probs.shape[1])]
        prob_df = pd.DataFrame(probs, columns=prob_cols)
        prob_df.insert(0, "id", ids)
        prob_df.insert(1, "true_idx", y_true)
        prob_df.insert(2, "pred_idx", y_pred)
        prob_csv = cfg.run_dir / f"probs_test_{run_stamp}.csv"
        prob_df.to_csv(prob_csv, index=False)
        print(f"Saved per-sample probabilities → {prob_csv}")

if __name__ == "__main__":
    main()