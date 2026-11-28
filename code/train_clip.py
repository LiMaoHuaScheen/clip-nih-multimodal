# -*- coding: utf-8 -*-
"""
train_clip.py - CLIP on NIH ChestX-ray14 multi-label classification.
3 arms:
  1. zero_shot      - frozen CLIP, prompt-based text scores (no training)
  2. linear_probe   - frozen CLIP vision tower + trainable linear head (14-dim BCE)
  3. finetune       - full CLIP vision tower + trainable linear head (small lr)

Data: NIH 7491 images, 14 disease classes (multi-label, no negatives).
Prompt template: "a chest X-ray showing {disease}".

Metrics: per-class AUC + macro-AUC + macro-F1 (threshold 0.5).
"""
from pathlib import Path
import os, random, argparse
import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # repo root
import os
os.environ["HF_HUB_OFFLINE"] = "1"  # CLIP already cached; skip network HEAD
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import os, csv, argparse, random, json, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import roc_auc_score, f1_score
from transformers import CLIPModel, CLIPProcessor

# ---- reproducibility ----
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def _feat(out):
    return out.pooler_output if hasattr(out,"pooler_output") and out.pooler_output is not None else out


CLS = ["Atelectasis","Cardiomegaly","Consolidation","Edema","Effusion","Emphysema",
       "Fibrosis","Hernia","Infiltration","Mass","Nodule","Pleural_Thickening",
       "Pneumonia","Pneumothorax"]
NCLS = len(CLS)
PROMPTS = [f"a chest X-ray showing {c.lower().replace('_',' ')}" for c in CLS]
DATA = ROOT / "chest_data"
IMGDIR = os.path.join(DATA, "images")
OUTDIR = ROOT / "output_clip"
os.makedirs(OUTDIR, exist_ok=True)

# ---- dataset ----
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
        x = Image.open(os.path.join(IMGDIR, img)).convert("RGB")
        return x, torch.tensor(mh)

# ---- collate with processor ----
def make_collate(processor, device):
    def _collate(batch):
        imgs = [b[0] for b in batch]
        ys = torch.stack([b[1] for b in batch])
        enc = processor(images=imgs, return_tensors="pt")
        return enc["pixel_values"].to(device), ys.to(device)
    return _collate

# ---- heads ----
class LinearHead(nn.Module):
    def __init__(self, clip_model, ncls):
        super().__init__()
        self.clip = clip_model
        for p in self.clip.parameters():
            p.requires_grad = False
        self.clip.eval()
        dim = self.clip.visual_projection.out_features
        self.head = nn.Linear(dim, ncls)
    def forward(self, pixel_values):
        with torch.no_grad():
            img_feat = _feat(self.clip.get_image_features(pixel_values=pixel_values))
        logits = self.head(img_feat.float())
        return logits

class FinetuneHead(nn.Module):
    def __init__(self, clip_model, ncls):
        super().__init__()
        self.clip = clip_model
        dim = self.clip.visual_projection.out_features
        self.head = nn.Linear(dim, ncls)
    def forward(self, pixel_values):
        img_feat = _feat(self.clip.get_image_features(pixel_values=pixel_values))
        logits = self.head(img_feat.float())
        return logits

# ---- zero-shot scoring ----
@torch.no_grad()
def zero_shot_scores(model, processor, loader, device):
    model.eval().to(device)
    # text features
    text_inputs = processor(text=PROMPTS, return_tensors="pt", padding=True, truncation=True).to(device)
    text_feat = _feat(model.get_text_features(**text_inputs))              # (NCLS, dim)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    all_scores = []; all_targets = []
    for pixel_values, y in loader:
        img_feat = _feat(model.get_image_features(pixel_values=pixel_values))
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        logits = img_feat @ text_feat.T                              # (B, NCLS)
        # Use raw cosine similarity for ranking (avoid sigmoid saturation)
        probs = logits.float()
        all_scores.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())
    return np.vstack(all_scores), np.vstack(all_targets)

# ---- evaluation ----
def evaluate_scores(scores, targets):
    aucs = []
    for j in range(NCLS):
        if targets[:,j].sum() > 0 and targets[:,j].sum() < len(targets):
            aucs.append(roc_auc_score(targets[:,j], scores[:,j]))
    macro_auc = float(np.mean(aucs)) if aucs else 0.0
    pred = (scores >= 0.5).astype(int)
    mf1 = float(f1_score(targets, pred, average="macro", zero_division=0))
    return macro_auc, mf1, aucs

@torch.no_grad()
def eval_head(model, loader, device):
    model.eval()
    ys=[]; ps=[]
    for pixel_values, y in loader:
        logits = model(pixel_values)
        probs = torch.sigmoid(logits).float()
        ps.append(probs.cpu().numpy()); ys.append(y.cpu().numpy())
    return np.vstack(ps), np.vstack(ys)

# ---- train head ----
def train_head(arm, model, tr_loader, va_loader, te_loader, device, epochs, lr):
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    hist = {"train_loss":[], "val_auc":[], "val_f1":[], "epoch_time_s":[]}
    best_auc = 0.0; best_ep = 0; patience = 3; bad = 0
    for ep in range(1, epochs+1):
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
        hist["train_loss"].append(tot/nb)
        hist["val_auc"].append(auc); hist["val_f1"].append(f1)
        hist["epoch_time_s"].append(round(dt,1))
        print(f"[{arm}] ep{ep} loss={tot/nb:.4f} val_auc={auc:.4f} val_f1={f1:.4f} t={dt:.1f}s", flush=True)
        if auc > best_auc:
            best_auc = auc; best_ep = ep; bad = 0
            torch.save(model.state_dict(), os.path.join(OUTDIR, f"{arm}_best.pt"))
        else:
            bad += 1
            if bad >= patience:
                print(f"[{arm}] early stop ep{ep}"); break
    # reload best + test
    model.load_state_dict(torch.load(os.path.join(OUTDIR, f"{arm}_best.pt"), map_location=device))
    ps, ys = eval_head(model, te_loader, device)
    tauc, tf1, percls = evaluate_scores(ps, ys)
    return {"arm":arm,"best_epoch":best_ep,"best_val_auc":best_auc,
            "test_auc":tauc,"test_f1":tf1,"per_class_auc":[round(a,4) for a in percls],
            "history":hist}

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "hf_cache" / "clip-vit-base-patch32"))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="zero_shot,linear_probe,finetune")
    ap.add_argument("--lr_linear", type=float, default=1e-3)
    ap.add_argument("--lr_ft", type=float, default=5e-6)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("loading CLIP from", args.model, flush=True)
    clip = CLIPModel.from_pretrained(args.model)
    processor = CLIPProcessor.from_pretrained(args.model)
    print("CLIP loaded", flush=True)

    tr = NihDS(os.path.join(DATA, "train.csv"))
    va = NihDS(os.path.join(DATA, "val.csv"))
    te = NihDS(os.path.join(DATA, "test.csv"))
    collate = make_collate(processor, device)
    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
    va_loader = DataLoader(va, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
    te_loader = DataLoader(te, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)

    all_res = []
    arms = args.arms.split(",")
    for arm in arms:
        if arm == "zero_shot":
            scores, targets = zero_shot_scores(clip, processor, te_loader, device)
            tauc, tf1, percls = evaluate_scores(scores, targets)
            res = {"arm":"zero_shot","test_auc":tauc,"test_f1":tf1,
                   "per_class_auc":[round(a,4) for a in percls],
                   "history":None,"note":"no training"}
            print(f"[zero_shot] TEST auc={tauc:.4f} f1={tf1:.4f}", flush=True)
            with open(os.path.join(OUTDIR,"zero_shot_result.json"),"w") as f:
                json.dump(res, f, indent=2)
            all_res.append(res)
        elif arm == "linear_probe":
            model = LinearHead(clip, NCLS).to(device)
            res = train_head("linear_probe", model, tr_loader, va_loader, te_loader, device, args.epochs, args.lr_linear)
            with open(os.path.join(OUTDIR,"linear_probe_result.json"),"w") as f:
                json.dump(res, f, indent=2)
            print(f"[linear_probe] TEST auc={res['test_auc']:.4f} f1={res['test_f1']:.4f} best_ep={res['best_epoch']}", flush=True)
            all_res.append(res)
            del model; torch.cuda.empty_cache()
        elif arm == "finetune":
            # fresh copy of CLIP (was frozen for linear probe)
            clip_ft = CLIPModel.from_pretrained(args.model)
            model = FinetuneHead(clip_ft, NCLS).to(device)
            res = train_head("finetune", model, tr_loader, va_loader, te_loader, device, args.epochs, args.lr_ft)
            with open(os.path.join(OUTDIR,"finetune_result.json"),"w") as f:
                json.dump(res, f, indent=2)
            print(f"[finetune] TEST auc={res['test_auc']:.4f} f1={res['test_f1']:.4f} best_ep={res['best_epoch']}", flush=True)
            all_res.append(res)
            del model; torch.cuda.empty_cache()
    with open(os.path.join(OUTDIR,"all_results.json"),"w") as f:
        json.dump(all_res, f, indent=2)
    print("ALL ARMS DONE", flush=True)

if __name__ == "__main__":
    main()
