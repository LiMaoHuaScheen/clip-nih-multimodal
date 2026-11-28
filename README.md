# CLIP on NIH Chest X-ray: Zero-Shot vs Fine-Tuning

Fine-tuning OpenAI CLIP (ViT-B/32) on a 7,491-image subset of NIH ChestX-ray14 for 14-disease multi-label classification. Compares three paradigms:

- **Zero-Shot** - CLIP's native text-image alignment, no training. 14 class prompts (e.g. "a chest X-ray showing Atelectasis").
- **Linear Probe** - freeze the vision tower, train a linear head (512→14) with BCE.
- **Fine-Tune** - end-to-end fine-tuning (lr=5e-6, AdamW, cosine schedule, early stopping).

## Results (test set, n=1125)

| Arm | Test macro-AUC | Test macro-F1 (thr=0.5) | Best epoch |
|---|---|---|---|
| Zero-Shot | 0.4926 | 0.0000 | - |
| Linear Probe | 0.6619 | 0.0515 | 8 / 8 |
| **Fine-Tune** | **0.6945** | **0.0651** | 5 / 8 |

CLIP zero-shot is at chance level on chest X-rays - the model has never seen radiographs and medical domain text does not align with the image encoder without fine-tuning. Fine-tuning unlocks a +0.20 AUC gain over zero-shot.

Per-class AUC (fine-tune arm): highest = Nodule (0.88); notable classes at 0.70-0.73 include Infiltration, Pleural Thickening, Pneumonia. Hernia and Fibrosis remain near chance due to severe class imbalance (60 and 173 positives respectively in 7,491 images).

## Figures

- `figures/three_arm_bar.png` - test macro-AUC and macro-F1 for all three arms
- `figures/finetune_curve.png` - validation macro-AUC per epoch (linear probe vs fine-tune vs zero-shot baseline)

## Setup

```bash
pip install -r requirements.txt
python code/download_data.py   # NIH parquet + CLIP weights from hf-mirror
python code/train_clip.py      # all 3 arms (edit ARM list at bottom to run subset)
python code/plot_clip.py       # regenerate figures from results JSONs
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

## License

MIT
