# -*- coding: utf-8 -*-
"""
plot_clip_perclass.py - per-class AUC comparison across CLIP arms.

Reads output_clip/{zero_shot,linear_probe,finetune,lora}_result.json,
produces a grouped bar chart of 14 per-class AUCs by arm.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output_clip"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CLS = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Emphysema",
       "Fibrosis","Hernia","Infiltration","Mass","Nodule","Pleural_Thickening",
       "Pneumonia","Pneumothorax"]
ARMS = ["zero_shot", "linear_probe", "finetune", "lora"]
ARM_LABELS = {"zero_shot":"Zero-shot", "linear_probe":"Linear probe",
              "finetune":"Full finetune", "lora":"LoRA finetune"}

def main():
    data = {}
    for arm in ARMS:
        p = OUT / f"{arm}_result.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                data[arm] = json.load(f)
    if not data:
        print("no arm result files found in", OUT); return
    arms = [a for a in ARMS if a in data]
    x = np.arange(len(CLS))
    width = 0.8 / len(arms)
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for i, arm in enumerate(arms):
        y = data[arm]["per_class_auc"]
        offset = (i - (len(arms) - 1) / 2) * width
        bars = ax.bar(x + offset, y, width, label=f"{ARM_LABELS[arm]} (macro {data[arm]['test_auc']:.3f})")
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in CLS], fontsize=9)
    ax.set_ylabel("Per-class ROC AUC")
    ax.set_title("CLIP on NIH ChestX-ray14: per-class AUC by arm")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="chance (0.5)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    out = FIG / "clip_perclass_auc.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("wrote", out)

if __name__ == "__main__":
    main()
