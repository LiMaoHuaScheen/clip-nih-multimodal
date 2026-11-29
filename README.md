# CLIP on NIH Chest X-ray: Zero-Shot vs Fine-Tuning vs LoRA

Fine-tuning OpenAI CLIP (ViT-B/32) on a 7,491-image subset of NIH ChestX-ray14 for 14-disease multi-label classification. Compares four paradigms:

- **Zero-Shot** - CLIP's native text-image alignment, no training. 14 class prompts (e.g. "a chest X-ray showing Atelectasis").
- **Linear Probe** - freeze the vision tower, train a linear head (512→14) with BCE.
- **Fine-Tune** - end-to-end fine-tuning (lr=5e-6, AdamW, cosine schedule, early stopping).
- **LoRA** - PEFT LoRA on q_proj/v_proj (r=8, alpha=16, dropout=0.1), linear head 512→14 BCE, lr=1e-3 AdamW, cosine schedule, early stopping.

## Results (test set, n=1125)

| Arm | Test macro-AUC | Test macro-F1 (thr=0.5) | Best epoch |
|---|---|---|---|
| Zero-Shot | 0.4926 | 0.0000 | - |
| Linear Probe | 0.6619 | 0.0515 | 8 / 8 |
| Fine-Tune | 0.6945 | 0.0651 | 5 / 8 |
| **LoRA** | **0.7117** | **0.0713** | 4 / 7 |

CLIP zero-shot is at chance level on chest X-rays - the model has never seen radiographs and medical domain text does not align with the image encoder without fine-tuning. Fine-tuning unlocks a +0.20 AUC gain over zero-shot. **LoRA beats both** (+0.22 AUC over zero-shot) while training only 0.20% of parameters (302K / 151M).

Per-class AUC (LoRA arm): highest = Nodule (0.88); notable classes at 0.70-0.73 include Edema (0.83), Pneumonia (0.82), Cardiomegaly (0.72), Infiltration (0.72), Atelectasis (0.71), Pneumothorax (0.71). Fibrosis and Consolidation remain below 0.60 due to severe class imbalance (Fibrosis 173, Consolidation 194 positives in 7,491 images).

Per-class AUC comparison across 4 arms:

- `figures/clip_perclass_auc.png` - grouped bar of per-class AUCs for all 4 arms

## Figures

- `figures/three_arm_bar.png` - test macro-AUC and macro-F1 for zero-shot / linear probe / fine-tune
- `figures/finetune_curve.png` - validation macro-AUC per epoch (linear probe vs fine-tune vs zero-shot baseline)
- `figures/clip_perclass_auc.png` - per-class AUC grouped bar for all 4 arms

## Setup

```bash
pip install -r requirements.txt
python code/download_data.py   # NIH parquet + CLIP weights from hf-mirror
python code/train_clip.py      # zero-shot + linear probe + fine-tune (edit ARM list at bottom)
python code/train_clip_lora.py # LoRA arm (r=8, alpha=16, PEFT on q_proj/v_proj)
python code/plot_clip.py       # regenerate 3-arm figures from results JSONs
python code/plot_clip_perclass.py  # regenerate per-class AUC figure (4 arms)
```

## Dataset

This repo does not ship the images. Uses the same 7,491-image subset as [`nih-chest-multilabel`](https://github.com/LiMaoHuaScheen/nih-chest-multilabel) (from `g-ronimo/NIH-Chest-X-ray-dataset_10k`). Place extracted PNGs and `labels.csv` under `chest_data/`.

CLIP weights are auto-downloaded from hf-mirror by `code/download_data.py`.

## Honest limitations

- **No patient-wise split.** Random stratified 70/15/15 split; some patient-level leakage across train/val/test is possible.
- **No negative class.** All 7,491 images contain at least one of the 14 diseases.
- **Small subset.** 7,491 images vs ~112k in full NIH ChestX-ray14.
- **Extreme class imbalance.** Hernia (60), Fibrosis (173) - macro-F1 stays low even with fine-tuning.
- **CLIP is not a radiology model.** Fine-tuning a 151M-param contrastive vision-language model on 5,243 training images is far below the compute budget of domain-specific radiology models (CheXNet, BiomedCLIP, etc.); the +0.20 AUC over zero-shot is expected but not competitive with supervised DenseNet (0.7427 macro-AUC, see `nih-chest-multilabel`).

## Few-Shot Data Efficiency (Linear Probe vs LoRA)

To study how much training data CLIP adaptation actually needs on chest X-rays, we subsample the 5,243-image train split to k ∈ {100, 500, 1000, 2000, 5243} (stratified, seed=42) and train both a frozen-feature linear probe and a LoRA (r=8) head at each k.

| k (train samples) | Linear probe AUC | LoRA AUC | Δ (LoRA - Linear) |
|---|---|---|---|
| 100 | 0.5651 | 0.4996 | **-0.0655** |
| 500 | 0.5857 | 0.6407 | **+0.0550** |
| 1000 | 0.6161 | 0.6772 | **+0.0611** |
| 2000 | 0.6483 | 0.6704 | +0.0221 |
| 5243 (full) | 0.6863 | **0.7075** | +0.0211 |

**Crossover point ≈ k=200-500.** Below ~200 samples, LoRA (302K trainable params) overfits and the frozen-feature linear head is more robust. Above k=500, LoRA consistently outperforms linear probe by +0.02 to +0.06 AUC, and its advantage is largest at intermediate data sizes (k=500-1000). At full data (k=5243), both converge to their best: LoRA 0.7075, linear 0.6863.

This is exactly the expected PEFT behavior: parameter-efficient fine-tuning pays a small data cost at the low-data regime but unlocks higher asymptotic performance.

- `figures/fewshot_curve.png` - two-panel figure: AUC vs k (left) and LoRA-linear delta (right)
- `code/train_clip_fewshot.py` - reproducible few-shot experiment
- `code/plot_clip_fewshot.py` - regenerates `figures/fewshot_curve.png`

## License

MIT

