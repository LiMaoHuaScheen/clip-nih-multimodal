# -*- coding: utf-8 -*-
"""Plot CLIP 3-arm results: bar chart + learning curves."""
import json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent  # repo root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = ROOT / "output_clip"
with open(os.path.join(OUT, "all_results.json"), encoding="utf-8") as f:
    all_res = json.load(f)

# ---- Figure 1: 3-arm bar (macro-AUC) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
labels = ["Zero-Shot", "Linear Probe", "Fine-Tune"]
aucs = [r["test_auc"] for r in all_res]
f1s = [r["test_f1"] for r in all_res]
colors = ["#95a5a6", "#3498db", "#e74c3c"]
bars1 = axes[0].bar(labels, aucs, color=colors)
axes[0].set_ylabel("Test Macro-AUC")
axes[0].set_title("CLIP on NIH Chest X-ray: 3-arm comparison")
axes[0].set_ylim(0, 1)
for bar, v in zip(bars1, aucs):
    axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
bars2 = axes[1].bar(labels, f1s, color=colors)
axes[1].set_ylabel("Test Macro-F1 (threshold=0.5)")
axes[1].set_title("Macro-F1 (14 classes, extreme imbalance)")
axes[1].set_ylim(0, max(f1s)*1.3)
for bar, v in zip(bars2, f1s):
    axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.002, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "three_arm_bar.png"), dpi=120, bbox_inches="tight")
plt.close()
print("saved three_arm_bar.png")

# ---- Figure 2: training curve (linear_probe + finetune) ----
fig, ax = plt.subplots(figsize=(10, 6))
for r, label, color in [
    (all_res[1], "Linear Probe", "#3498db"),
    (all_res[2], "Fine-Tune", "#e74c3c"),
]:
    hist = r.get("history", {})
    if hist and "val_auc" in hist:
        ep = list(range(1, len(hist["val_auc"])+1))
        ax.plot(ep, hist["val_auc"], "o-", color=color, label=label, linewidth=2)
ax.axhline(all_res[0]["test_auc"], color="gray", linestyle="--", linewidth=1.5,
           label=f'Zero-Shot (no training) = {all_res[0]["test_auc"]:.4f}')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Macro-AUC")
ax.set_title("CLIP fine-tuning progression on NIH Chest")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "finetune_curve.png"), dpi=120, bbox_inches="tight")
plt.close()
print("saved finetune_curve.png")
print("DONE")
