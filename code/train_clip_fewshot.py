# -*- coding: utf-8 -*-
"""
train_clip_fewshot.py - Few-shot data-efficiency comparison: linear probe vs LoRA.

Subsamples train.csv to k in {100, 500, 1000, 2000, full} via stratified sampling,
trains both linear_probe (frozen CLIP features + linear head) and LoRA (PEFT on q_proj/v_proj),
reports test macro-AUC at each k for both methods.
"""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(os.path.join(os.path.dirname(__file__), "..", "tmp", "torch_cache"))
os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
import getpass
if not hasattr(getpass, "_orig_getuser"):
    getpass._orig_getuser = getpass.getuser
    getpass.getuser = lambda: "user"

import csv, argparse, random, json, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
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

# ---- reuse NihDS from train_clip_lora.py ----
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

# ---- subsample: stratified by "has any positive in class j" for rare classes ----
def subsample_train(csvf, k, seed=SEED):
    """Stratified subsample: for k=full return all; else prioritize retaining
    at least one positive per rare class, then fill uniformly."""
    items = []
    with open(csvf, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            mh = [int(x) for x in r["multi_hot"].split(",")]
            items.append((r["image"], mh))
    if k >= len(items):
        return items
    rng = random.Random(seed)
    # 1. force include 1 positive per class (smallest first)
    per_class_pos = {j: [i for i,(im,mh) in enumerate(items) if mh[j]==1] for j in range(NCLS)}
    chosen = set()
    for j in range(NCLS):
        positives = per_class_pos[j]
        if positives and len(chosen) < k:
            chosen.add(rng.choice(positives))
    # 2. fill remaining uniformly
    remaining = [i for i in range(len(items)) if i not in chosen]
    rng.shuffle(remaining)
    for i in remaining:
        if len(chosen) >= k: break
        chosen.add(i)
    return [items[i] for i in sorted(chosen)]

def subsampled_ds(csvf, k, seed=SEED):
    ds = NihDS(csvf)
    if k >= len(ds):
        return ds
    sub = subsample_train(csvf, k, seed)
    class SubDS(Dataset):
        def __len__(self): return len(sub)
        def __getitem__(self, i):
            img, mh = sub[i]
            x = Image.open(str(IMGDIR / img)).convert("RGB")
            return x, torch.tensor(np.array(mh, dtype=np.float32))
    return SubDS()

# ---- evaluation ----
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

# ---- feature cache for linear probe ----
@torch.no_grad()
def precompute_features(clip_model, processor, ds, device, batch=64):
    clip_model.eval().to(device)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0, collate_fn=make_collate(processor, device))
    feats = []; labels = []
    for pixel_values, y in loader:
        out = clip_model.get_image_features(pixel_values=pixel_values)
        f = _feat(out).float().cpu()
        feats.append(f); labels.append(y.cpu())
    return torch.cat(feats), torch.cat(labels)

class FeatLinearHead(nn.Module):
    def __init__(self, dim, ncls):
        super().__init__()
        self.head = nn.Linear(dim, ncls)
    def forward(self, feats):
        return self.head(feats)

def train_linear_probe(feats, labels, va_feats, va_labels, te_feats, te_labels,
                       device, epochs=50, lr=1e-3, patience=5):
    dim = feats.shape[1]
    model = FeatLinearHead(dim, NCLS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    tr_ds = TensorDataset(feats.to(device), labels.to(device))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)
    best_auc = 0.0; best_ep = 0; bad = 0
    best_state = None
    hist = {"train_loss":[], "val_auc":[]}
    for ep in range(1, epochs+1):
        model.train(); tot=0.0; nb=0
        for f, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(f)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            va_logits = model(va_feats.to(device)).sigmoid().cpu().numpy()
        auc, _, _ = evaluate_scores(va_logits, va_labels.numpy())
        hist["train_loss"].append(tot/nb); hist["val_auc"].append(auc)
        if auc > best_auc:
            best_auc = auc; best_ep = ep; bad = 0
            best_state = {k: v.clone() for k,v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = model(te_feats.to(device)).sigmoid().cpu().numpy()
    tauc, tf1, percls = evaluate_scores(te_logits, te_labels.numpy())
    return {"arm":"linear_probe", "best_epoch":best_ep, "best_val_auc":best_auc,
            "test_auc":tauc, "test_f1":tf1,
            "per_class_auc":[round(a,4) for a in percls],
            "history":hist}

# ---- LoRA head (same as train_clip_lora.py) ----
class LoraHead(nn.Module):
    def __init__(self, clip_model, ncls, r=8, alpha=16, dropout=0.1):
        super().__init__()
        self.clip = clip_model
        for p in self.clip.parameters():
            p.requires_grad = False
        lora_cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                              target_modules=["q_proj","v_proj"], bias="none")
        self.clip = get_peft_model(self.clip, lora_cfg)
        for n, p in self.clip.named_parameters():
            if "text_model" in n:
                p.requires_grad = False
        dim = self.clip.base_model.model.visual_projection.out_features
        self.head = nn.Linear(dim, ncls)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[LoraHead] trainable={trainable:,}/{total:,} ({100*trainable/total:.2f}%)", flush=True)
    def forward(self, pixel_values):
        out = self.clip.get_image_features(pixel_values=pixel_values)
        img_feat = _feat(out)
        return self.head(img_feat.float())

def train_lora(model, tr_loader, va_loader, te_loader, device, epochs, lr, tag="lora"):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCEWithLogitsLoss()
    best_auc = 0.0; best_ep = 0; patience = 3; bad = 0
    best_state = None
    hist = {"train_loss":[], "val_auc":[]}
    for ep in range(1, epochs+1):
        t0 = time.time()
        model.train(); tot=0.0; nb=0
        for pixel_values, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(pixel_values)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        ps, ys = eval_head(model, va_loader, device)
        auc, _, _ = evaluate_scores(ps, ys)
        hist["train_loss"].append(tot/nb); hist["val_auc"].append(auc)
        dt = time.time() - t0
        print(f"[{tag}] ep{ep} loss={tot/nb:.4f} val_auc={auc:.4f} t={dt:.1f}s", flush=True)
        if auc > best_auc:
            best_auc = auc; best_ep = ep; bad = 0
            best_state = {k: v.clone().cpu() for k,v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f"[{tag}] early stop ep{ep}", flush=True); break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k,v in best_state.items()})
    ps, ys = eval_head(model, te_loader, device)
    tauc, tf1, percls = evaluate_scores(ps, ys)
    return {"arm":"lora", "best_epoch":best_ep, "best_val_auc":best_auc,
            "test_auc":tauc, "test_f1":tf1,
            "per_class_auc":[round(a,4) for a in percls],
            "history":hist}

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--ks", default="100,500,1000,2000,5243",
                    help="comma-separated training subset sizes")
    ap.add_argument("--lora-epochs", type=int, default=12)
    ap.add_argument("--lora-lr", type=float, default=1e-3)
    ap.add_argument("--linear-epochs", type=int, default=50)
    ap.add_argument("--linear-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ks = [int(x) for x in args.ks.split(",")]
    print(f"device={device} ks={ks}", flush=True)

    clip = CLIPModel.from_pretrained(args.model)
    processor = CLIPProcessor.from_pretrained(args.model)

    # Precompute features for linear probe once on full val/test + per-k train
    print("[fewshot] precomputing val/test features...", flush=True)
    va_ds = NihDS(str(DATA / "val.csv"))
    te_ds = NihDS(str(DATA / "test.csv"))
    va_feats, va_labels = precompute_features(clip, processor, va_ds, device, batch=args.batch)
    te_feats, te_labels = precompute_features(clip, processor, te_ds, device, batch=args.batch)
    print(f"  val={tuple(va_feats.shape)} test={tuple(te_feats.shape)}", flush=True)

    results = []
    for k in ks:
        print(f"\n========== k={k} ==========", flush=True)
        # --- linear probe ---
        t0 = time.time()
        tr_ds_k = subsampled_ds(str(DATA / "train.csv"), k, seed=args.seed)
        tr_feats, tr_labels = precompute_features(clip, processor, tr_ds_k, device, batch=args.batch)
        print(f"[linear k={k}] features {tuple(tr_feats.shape)} precomputed in {time.time()-t0:.1f}s", flush=True)
        t1 = time.time()
        lin_res = train_linear_probe(tr_feats, tr_labels, va_feats, va_labels,
                                     te_feats, te_labels, device,
                                     epochs=args.linear_epochs, lr=args.linear_lr)
        lin_time = time.time() - t1
        lin_res["k"] = k; lin_res["train_time_s"] = round(lin_time, 1)
        print(f"[linear k={k}] TEST auc={lin_res['test_auc']:.4f} f1={lin_res['test_f1']:.4f} best_ep={lin_res['best_epoch']} t={lin_time:.1f}s", flush=True)
        results.append(lin_res)

        # --- LoRA ---
        print(f"[lora k={k}] starting...", flush=True)
        t2 = time.time()
        # reload CLIP fresh to avoid accumulating PEFT layers
        del clip
        torch.cuda.empty_cache()
        clip = CLIPModel.from_pretrained(args.model)
        lora_model = LoraHead(clip, NCLS, r=8, alpha=16).to(device)
        collate = make_collate(processor, device)
        tr_loader = DataLoader(tr_ds_k, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate)
        va_loader = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
        te_loader = DataLoader(te_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate)
        lora_res = train_lora(lora_model, tr_loader, va_loader, te_loader, device,
                              epochs=args.lora_epochs, lr=args.lora_lr, tag=f"lora_k{k}")
        lora_time = time.time() - t2
        lora_res["k"] = k; lora_res["train_time_s"] = round(lora_time, 1)
        print(f"[lora k={k}] TEST auc={lora_res['test_auc']:.4f} f1={lora_res['test_f1']:.4f} best_ep={lora_res['best_epoch']} t={lora_time:.1f}s", flush=True)
        results.append(lora_res)

        # free LoRA model
        del lora_model, clip
        torch.cuda.empty_cache()
        # reload fresh CLIP for next iteration
        clip = CLIPModel.from_pretrained(args.model)

    out_path = OUTDIR / "fewshot_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nsaved {out_path}", flush=True)
    # summary table
    print("\n=== SUMMARY ===", flush=True)
    print(f"{'k':>6} {'linear_auc':>12} {'lora_auc':>10} {'delta':>8}", flush=True)
    for i in range(0, len(results), 2):
        lin = results[i]; lora = results[i+1]
        delta = lora["test_auc"] - lin["test_auc"]
        print(f"{lin['k']:>6} {lin['test_auc']:>12.4f} {lora['test_auc']:>10.4f} {delta:>+8.4f}", flush=True)

if __name__ == "__main__":
    main()
