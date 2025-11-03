#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, shutil, random
from pathlib import Path
import numpy as np
import pandas as pd

class CFG:
    seed = 42 
    
    dataset_path="../../dataset"

    train = 0.7
    val = 0.15
    test = 0.15

def stratified_split(df: pd.DataFrame, label_col="label", ratios=(0.7,0.15,0.15), seed=42) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    for lab, idxs in df.groupby(label_col).groups.items():
        idxs = list(idxs); rng.shuffle(idxs)
        n=len(idxs); n_tr=int(round(ratios[0]*n)); n_va=int(round(ratios[1]*n))
        split.iloc[idxs[:n_tr]]="train"
        split.iloc[idxs[n_tr:n_tr+n_va]]="val"
        split.iloc[idxs[n_tr+n_va:]]="test"
    split.fillna("test", inplace=True)
    return split

def materialize(df: pd.DataFrame, root: Path, img_col="out_image", msk_col="out_mask"):
    for sp in ["train","val","test"]:
        d = df[df["split"]==sp]
        if d.empty: 
            print(f"[WARN] empty split {sp}"); 
            continue
        img_dst = root/sp/"images_512"
        msk_dst = root/sp/"masks_512"
        img_dst.mkdir(parents=True, exist_ok=True)
        msk_dst.mkdir(parents=True, exist_ok=True)
        for _, r in d.iterrows():
            si, sm = Path(r[img_col]), Path(r[msk_col])
            shutil.copy2(si, img_dst/si.name)
            shutil.copy2(sm, msk_dst/sm.name)
        d.to_csv(root/f"manifest_{sp}.csv", index=False)
        print(f"[INFO] {sp}: {len(d)} rows, files copied.")

def main():
    cfg = CFG()
    root = Path(cfg.dataset_path)
    mpath = root / "manifest.csv"
    df = pd.read_csv(mpath)
    if "label" not in df.columns:
        raise ValueError("manifest.csv must contain 'label' column.")

    df["split"] = stratified_split(df, "label", (cfg.train, cfg.val, cfg.test), cfg.seed)
    df.to_csv(mpath, index=False)
    print(f"[DONE] Updated manifest with split → {mpath}")

    materialize(df, root, img_col="out_image", msk_col="out_mask")

if __name__ == "__main__":
    main()
