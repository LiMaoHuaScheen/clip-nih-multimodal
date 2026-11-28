# -*- coding: utf-8 -*-
"""Download NIH ChestX-ray 10k subset + CLIP weights.

Dataset: g-ronimo/NIH-Chest-X-ray-dataset_10k (HF, ~436MB parquet)
CLIP weights: openai/clip-vit-base-patch32 (HF, ~605MB pytorch_model.bin)
"""
import os, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "chest_data"
HF_MIRROR = "https://hf-mirror.com"

def download(url, dest):
    print(f"[dl] {url}")
    print(f"  -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"  done ({dest.stat().st_size / 1e6:.1f} MB)")

def main():
    DATA.mkdir(exist_ok=True)

    # 1) NIH 10k parquet
    parq = DATA / "train-00000-of-00001.parquet"
    if not parq.exists():
        url = "https://hf-mirror.com/datasets/g-ronimo/NIH-Chest-X-ray-dataset_10k/resolve/main/data/train-00000-of-00001.parquet"
        download(url, parq)
    else:
        print(f"[skip] {parq.name} exists")

    # 2) CLIP weights
    clip_dir = ROOT / "hf_cache" / "clip-vit-base-patch32"
    clip_dir.mkdir(parents=True, exist_ok=True)
    for fn in ["config.json", "vocab.txt", "tokenizer_config.json", "preprocessor_config.json"]:
        p = clip_dir / fn
        if not p.exists():
            download(f"{HF_MIRROR}/openai/clip-vit-base-patch32/resolve/main/{fn}", p)
        else:
            print(f"[skip] {fn}")
    bin_p = clip_dir / "pytorch_model.bin"
    if not bin_p.exists():
        download(f"{HF_MIRROR}/openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin", bin_p)
    else:
        print(f"[skip] pytorch_model.bin ({bin_p.stat().st_size / 1e6:.0f} MB)")

    print("\nDone. Next: python code/train_clip.py --mode zero_shot --data-root chest_data")

if __name__ == "__main__":
    main()
