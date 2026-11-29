# -*- coding: utf-8 -*-
"""plot_clip_fewshot.py - Few-shot data-efficiency curve: linear probe vs LoRA."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output_clip"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

with open(OUT / "fewshot_result.json", "r", encoding="utf-8") as f:
    results = json.load(f)

# group by arm
linear = sorted([r for r in results if r["arm"]=="linear_probe"], key=lambda r: r["k"])
lora = sorted([r for r in results if r["arm"]=="lora"], key=lambda r: r["k"])
ks = [r["k"] for r in linear]
lin_auc = [r["test_auc"] for r in linear]
lora_auc = [r["test_auc"] for r in lora]

# log-x axis is better for k=100..5243
import numpy as np
xs = np.arange(len(ks))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# left: full curve
ax = axes[0]
ax.plot(xs, lin_auc, "o-", label="Linear probe", linewidth=2, markersize=8, color="#2E86AB")
ax.plot(xs, lora_auc, "s-", label="LoRA (r=8)", linewidth=2, markersize=8, color="#E63946")
# annotate crossover
for i, (x, l, lo) in enumerate(zip(xs, lin_auc, lora_auc)):
    ax.annotate(f"{l:.3f}", (x, l), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color="#2E86AB")
    ax.annotate(f"{lo:.3f}", (x, lo), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9, color="#E63946")
ax.set_xticks(xs)
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel("Training samples (k)")
ax.set_ylabel("Test macro-AUC")
ax.set_title("CLIP on NIH Chest: Data Efficiency (Linear Probe vs LoRA)")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

# right: delta curve (LoRA - Linear)
ax2 = axes[1]
delta = [l - li for l, li in zip(lora_auc, lin_auc)]
colors = ["#E63946" if d > 0 else "#2E86AB" for d in delta]
bars = ax2.bar(xs, delta, color=colors, alpha=0.7, edgecolor="black", linewidth=0.5)
ax2.axhline(0, color="black", linewidth=0.8)
for x, d in zip(xs, delta):
    ax2.annotate(f"{d:+.3f}", (x, d), textcoords="offset points",
                 xytext=(0, 8 if d > 0 else -14), ha="center", fontsize=10, fontweight="bold")
ax2.set_xticks(xs)
ax2.set_xticklabels([str(k) for k in ks])
ax2.set_xlabel("Training samples (k)")
ax2.set_ylabel("LoRA - Linear (AUC delta)")
ax2.set_title("LoRA Advantage vs Data Size")
ax2.grid(alpha=0.3, axis="y")

plt.tight_layout()
out_path = FIG / "fewshot_curve.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"wrote {out_path}")
print(f"\nSummary:")
print(f"{'k':>6} {'linear':>8} {'lora':>8} {'delta':>8}")
for k, l, lo in zip(ks, lin_auc, lora_auc):
    print(f"{k:>6} {l:>8.4f} {lo:>8.4f} {lo-l:>+8.4f}")
