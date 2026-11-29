# -*- coding: utf-8 -*-
"""
train_clip_lora.py - LoRA fine-tuning of CLIP vision tower on NIH ChestX-ray14.

4th arm extending train_clip.py: applies PEFT LoRA to vision tower attention
layers (q_proj/v_proj) + linear head, compares against full finetune arm.

Data: NIH 7491 images, 14 classes (multi-label, no negatives).
Metrics: macro-AUC + macro-F1 + per-class AUC.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(os.path.join(os.path.dirname(__file__), "..", "tmp", "torch_cache"))
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
# Windows workaround: peft -> transformers -> torch._dynamo calls getpass.getuser()
# which tries to import 'pwd' (POSIX-only). Monkey-patch before importing peft.
import getpass
if not hasattr(getpass, "_orig_getuser"):
    getpass._orig_getuser = getpass.getuser
    getpass.getuser = lambda: "BELLATOR"
import csv, argparse, random, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score
from transformers import CLIPModel, CLIPProcessor
from peft import LoraConfig, get_peft_model

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def _feat(out):
    return out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out

CLS = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Emphysema",
       "Fibrosis","Hernia","Infiltration","Mass","Nodule","Pleural_Thickening",
       "Pneumonia","Pneumothorax"]
NCLS = len(CLS)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "chest_data"
OUTDIR = ROOT / "output_clip"
OUTDIR.mkdir(parents=True, exist_ok=True)
IMGDIR = DATA / "images"
MODEL_DEFAULT = str(ROOT / "hf_cache" / "clip-vit-base-patch32")

class NihDS(Dataset):
    def __init__(self, csvf):
        self.items = []
        with open(csvf, encoding="utf-8") as f:
            rd = csv.DictReader(f)
            for r in rd:
                mh = [int(x) for x in r["multi_hot"].split(",")]
                self.items.append((r["image"], np.array(mh, dtype=np.float32)))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        img, mh = self.items[i]
        x = Image.open(str(IMGDIR / img)).convert("RGB")
        return x, torch.tensor(mh)

def make_collate(processor, device):
    def _collate(batch):
        imgs = [b[0] for b in batch]
        ys = torch.stack([b[1] for b in batch])
        enc = processor(images=imgs, return_tensors="pt")
        return enc["pixel_values"].to(device), ys.to(device)
    return _collate

class LoraHead(nn.Module):
    """CLIP vision tower wrapped with LoRA + trainable linear head."""
    def __init__(self, clip_model, ncls, r=8, alpha=16, dropout=0.1):
        super().__init__()
        self.clip = clip_model
        # freeze everything first
        for p in self.clip.parameters():
            p.requires_grad = False
        # apply LoRA only to vision tower attention q_proj + v_proj
        lora_cfg = LoraConfig(
            r=r, lora_alpha=alpha, lora_dropout=dropout,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        self.clip = get_peft_model(self.clip, lora_cfg)
        # freeze text tower entirely (we don't use it, but LoRA might have touched it)
        for n, p in self.clip.named_parameters():
            if "text_model" in n:
                p.requires_grad = False
        dim = self.clip.base_model.model.visual_projection.out_features
        self.head = nn.Linear(dim, ncls)
        # print trainable param count
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[LoraHead] trainable={trainable:,}/{total:,} ({100*trainable/total:.2f}%)", flush=True)
    def forward(self, pixel_values):
        out = self.clip.get_image_features(pixel_values=pixel_values)
        img_feat = _feat(out)
        return self.head(img_feat.float())

@torch.no_grad()
def eval_head(model, loader, device):
    model.eval()
    ys = []; ps = []
    for pixel_values, y in loader:
        logits = model(pixel_values)
        probs = torch.sigmoid(logits).float()
        ps.append(probs.cpu().numpy()); ys.append(y.cpu().numpy())
    return np.vstack(ps), np.vstack(ys)

def evaluate_scores(scores, targets):
    aucs = []
    for j in range(NCLS):
        if targets[:, j].sum() > 0 and targets[:, j].sum() < len(targets):
            aucs.append(roc_auc_score(targets[:, j], scores[:, j]))
    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    pred = (scores >= 0.5).astype(int)
    mf1 = float(f1_score(targets, pred, average="macro", zero_division=0))
    return macro_auc, mf1, aucs

def train_lora(model, tr_loader, va_loader, te_loader, device, epochs, lr):
    # only parameters that require grad
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    hist = {"train_loss":[], "val_auc":[], "val_f1":[], "epoch_time_s":[]}
    best_auc = 0.0; best_ep = 0; patience = 3; bad = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0; nb = 0
        for pixel_values, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(pixel_values)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        dt = time.time() - t0
        ps, ys = eval_head(model, va_loader, device)
        auc, f1, _ = evaluate_scores(ps, ys)
        hist["train_loss"].append(tot / nb)
        hist["val_auc"].append(auc); hist["val_f1"].append(f1)
        hist["epoch_time_s"].append(round(dt, 1))
        print(f"[lora] ep{ep} loss={tot/nb:.4f} val_auc={auc:.4f} val_f1={f1:.4f} t={dt:.1f}s", flush=True)
        if auc > best_auc:
            best_auc = auc; best_ep = ep; bad = 0
            torch.save(model.state_dict(), str(OUTDIR / "lora_best.pt"))
        else:
            bad += 1
            if bad >= patience:
                print(f"[lora] early stop ep{ep}", flush=True); break
    model.load_state_dict(torch.load(str(OUTDIR / "lora_best.pt"), map_location=device))
    ps, ys = eval_head(model, te_loader, device)
    tauc, tf1, percls = evaluate_scores(ps, ys)
    return {"arm":"lora", "best_epoch":best_ep, "best_val_auc":best_auc,
            "test_auc":tauc, "test_f1":tf1,
            "per_class_auc":[round(a, 4) for a in percls],
            "history":hist}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device} model={args.model} r={args.r} alpha={args.alpha}", flush=True)
    clip = CLIPModel.from_pretrained(args.model)
    processor = CLIPProcessor.from_pretrained(args.model)
    model = LoraHead(clip, NCLS, r=args.r, alpha=args.alpha).to(device)
    tr = NihDS(str(DATA / "train.csv"))
    va = NihDS(str(DATA / "val.csv"))
    te = NihDS(str(DATA / "test.csv"))
    collate = make_collate(processor, device)
    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
    va_loader = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
    te_loader = DataLoader(te, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
    res = train_lora(model, tr_loader, va_loader, te_loader, device, args.epochs, args.lr)
    out = OUTDIR / "lora_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"[lora] TEST auc={res['test_auc']:.4f} f1={res['test_f1']:.4f} best_ep={res['best_epoch']}", flush=True)
    print(f"saved {out}", flush=True)

if __name__ == "__main__":
    main()
