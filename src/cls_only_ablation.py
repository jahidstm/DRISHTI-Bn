"""
DRISHTI-XAI -- Task 1.1: Ablation -- Classification Only (lambda_cap = 0)
==========================================================================
This ablation study removes the captioning loss entirely (lambda_cap = 0),
training the FULL DisasterNet-v2 multimodal architecture (ViT + BanglaBERT +
Cross-Attention Decoder) using ONLY the classification loss.

Research Question:
    Does the captioning auxiliary loss help classification? Or does it hurt it?
    i.e., what is the effect of lambda_cap on classification performance?

Loss equation:
    Full  model: L = lambda_cls * L_cls + lambda_cap * L_cap  (lambda_cap=0.5)
    THIS script: L = lambda_cls * L_cls + 0 * L_cap           (lambda_cap=0.0)

Architecture: IDENTICAL to DisasterNet-v2 (ViT + BanglaBERT + LoRA + Decoder)
              Only the training objective changes.

Comparison targets:
    Task 0.3: DisasterNet-v2  (lambda_cap=0.5)  -> Macro F1 = 77.95%
    Task 0.5: ViT-Only        (no text at all)  -> Macro F1 = 78.64%
    Task 1.1: CLS-Only ablation (lambda_cap=0)  -> ???

Expected runtime: ~30-40 min on T4 GPU (10 epochs).

Usage:
    python cls_only_ablation.py --epochs 10 --batch_size 16
"""

import os, sys, random, argparse
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoModel, ViTModel, AutoTokenizer
from peft import LoraConfig, get_peft_model
from sklearn.metrics import (f1_score, precision_score,
                              recall_score, confusion_matrix)

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from data_loader import (
    DEFAULT_GROUPED_SPLIT,
    build_image_transform,
    get_split_indices as _get_split_indices,
)

# ---------- Config -----------------------------------------------------------
ROOT_DIR    = os.path.dirname(_SRC_DIR)
CSV_PATH    = os.path.join(ROOT_DIR, "data", "processed", "master_dataset_translated.csv")
IMG_DIR     = os.path.join(ROOT_DIR, "data", "processed")
LABEL_NAMES = ["Severe_Damage", "Humanitarian_Rescue", "Affected_People"]
LABEL_MAP   = {n: i for i, n in enumerate(LABEL_NAMES)}
RANDOM_SEED = 42
EPOCHS      = 10
BATCH_SIZE  = 16
LR          = 1e-4
MAX_LEN     = 128
VOCAB_SIZE  = 32000

# THE KEY ABLATION PARAMETER
LAMBDA_CLS  = 1.0
LAMBDA_CAP  = 0.0  # <-- This is the ablation: captioning loss = OFF

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BERT_ID     = "csebuetnlp/banglabert"


# ---------- Reproducibility --------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[+] Random seed fixed: {seed} (deterministic mode ON)")

def seed_worker(worker_id):
    ws = torch.initial_seed() % 2**32
    np.random.seed(ws); random.seed(ws)


# ---------- Dataset (Multimodal: image + text) --------------------------------
class MultimodalDataset(Dataset):
    def __init__(self, csv_file, root_dir, tokenizer, max_len=MAX_LEN, norm="vit", transform=None):
        self.df       = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.tokenizer= tokenizer
        self.max_len  = max_len

        # Detect caption column (same logic as BanglaBERT baseline)
        for col in ["bangla_caption", "bengali_caption", "caption_bn",
                    "caption", "text"]:
            if col in self.df.columns:
                self.text_col = col
                break
        else:
            raise ValueError(f"No caption column found. Available: "
                             f"{list(self.df.columns)}")
        print(f"[+] Using text column: '{self.text_col}'")
        self.df[self.text_col] = self.df[self.text_col].fillna("").astype(str)
        self.df["label_id"] = self.df["macro_label"].map(LABEL_MAP)

        self.transform = transform if transform is not None else build_image_transform(norm=norm)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(
            os.path.join(self.root_dir, row["image_path"])
        ).convert("RGB")
        pixel_values = self.transform(img)

        enc = self.tokenizer(
            row[self.text_col],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "pixel_values":  pixel_values,
            "input_ids":     enc["input_ids"].squeeze(0),
            "attention_mask":enc["attention_mask"].squeeze(0),
            "labels":        torch.tensor(row["label_id"], dtype=torch.long)
        }


def get_split_indices(csv_path, rs=42, use_grouped=True, split_csv=DEFAULT_GROUPED_SPLIT):
    return _get_split_indices(
        csv_path, random_state=rs, use_grouped=use_grouped, split_csv=split_csv
    )


# ---------- LoRA target detection (works across HF model versions) ------------
def _find_lora_targets(model, candidates):
    """Return the subset of candidate names that actually exist as
    named modules in *model*.  Raises if none are found."""
    names = {name.split(".")[-1] for name, _ in model.named_modules()}
    found = [c for c in candidates if c in names]
    if not found:
        raise ValueError(
            f"None of {candidates} found in model. "
            f"Available leaf names (sample): {list(names)[:20]}"
        )
    return found


# ---------- Model (DisasterNet-v2 architecture, identical to train.py) -------
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class DisasterNetAblation(nn.Module):
    """
    DRISHTI-Bn CLS-Only architecture.
    Note: `include_decoder=True` is kept as default solely so legacy checkpoints
    (e.g. models/cls_only_grouped_s42.pt loaded by app.py / bd_external_eval.py)
    load with strict=True; new training runs should pass `include_decoder=False`.
    """
    def __init__(self, num_classes=3, vocab_size=VOCAB_SIZE,
                 lora_r=8, lora_alpha=16, use_lora=True,
                 train_pooler=False, include_decoder=True):
        super().__init__()
        self.include_decoder = include_decoder
        # --- Encoders ---
        self.vision_encoder = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k")
        self.text_encoder   = AutoModel.from_pretrained(BERT_ID)

        if use_lora:
            print(f"[+] Injecting LoRA adapters (r={lora_r}, alpha={lora_alpha}, train_pooler={train_pooler})...")
            vit_target  = _find_lora_targets(self.vision_encoder, ["query", "value", "q_proj", "v_proj"])
            bert_target = _find_lora_targets(self.text_encoder,  ["query", "value", "q_proj", "v_proj"])
            print(f"    ViT  LoRA targets : {vit_target}")
            print(f"    BERT LoRA targets : {bert_target}")

            vit_kwargs = dict(
                r=lora_r, lora_alpha=lora_alpha,
                target_modules=vit_target,
                lora_dropout=0.1, bias="none",
            )
            if train_pooler:
                vit_kwargs["modules_to_save"] = ["pooler"]
            vit_lora = LoraConfig(**vit_kwargs)
            bert_lora = LoraConfig(
                r=lora_r, lora_alpha=lora_alpha,
                target_modules=bert_target,
                lora_dropout=0.1, bias="none"
            )
            self.vision_encoder = get_peft_model(self.vision_encoder, vit_lora)
            self.text_encoder   = get_peft_model(self.text_encoder,   bert_lora)
        else:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        # --- Fusion Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(768 + 768, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        # --- Caption Decoder (legacy strict=True compatibility only; off for new runs) ---
        if include_decoder:
            self.d_model          = 768
            self.decoder_embedding= nn.Embedding(vocab_size, self.d_model)
            self.pos_encoder      = PositionalEncoding(self.d_model)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=768, nhead=8, dim_feedforward=2048,
                dropout=0.1, batch_first=True
            )
            self.caption_decoder  = nn.TransformerDecoder(decoder_layer,
                                                           num_layers=3)
            self.vocab_projector  = nn.Linear(self.d_model, vocab_size)

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[+] CLS-Only model ready -- Trainable: {trainable:,} / {total:,} "
              f"({100*trainable/total:.2f}%)")

    def forward_cls(self, pixel_values, input_ids, attention_mask):
        """Classification forward (used in this ablation)."""
        vis  = self.vision_encoder(pixel_values=pixel_values).pooler_output
        txt  = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]
        return self.classifier(torch.cat([vis, txt], dim=1))


# ---------- Metrics ----------------------------------------------------------
def report(y_true, y_pred, title="CLS-Only Ablation"):
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
    mp  = precision_score(y_true, y_pred, average="macro", zero_division=0)*100
    mr  = recall_score(y_true, y_pred, average="macro", zero_division=0) * 100
    pf1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    pp  = precision_score(y_true, y_pred, average=None, zero_division=0)
    pr  = recall_score(y_true, y_pred, average=None, zero_division=0)
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    w = 62
    print(f"\n{'='*w}")
    print(f"  Task 1.1 -- {title} (TEST SET)")
    print(f"{'='*w}")
    print(f"  Macro F1        : {mf1:.2f}%")
    print(f"  Macro Precision : {mp:.2f}%")
    print(f"  Macro Recall    : {mr:.2f}%")
    print("\n  Per-class breakdown:")
    for i, n in enumerate(LABEL_NAMES):
        print(f"    [{n:<22}] P={pp[i]:.4f}  R={pr[i]:.4f}  F1={pf1[i]:.4f}")
    print("\n  Confusion Matrix (rows=actual, cols=predicted):")
    print("  " + " "*16 + "".join(f"  {n[:8]:>8}" for n in LABEL_NAMES))
    rl = ["Severe_Damag", "Humanitarian", "Affected_Peo"]
    for i, r in enumerate(rl):
        print(f"  {r:<14}  " + "  ".join(f"{cm[i][j]:>8}" for j in range(3)))
    print(f"{'='*w}")
    return mf1


# ---------- Train / Eval -----------------------------------------------------
def train_epoch(model, loader, opt, crit_cls, scaler):
    model.train()
    tl, nc, nt = 0.0, 0, 0
    for batch in loader:
        pv  = batch["pixel_values"].to(DEVICE)
        ids = batch["input_ids"].to(DEVICE)
        msk = batch["attention_mask"].to(DEVICE)
        lbl = batch["labels"].to(DEVICE)

        opt.zero_grad()
        if scaler:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model.forward_cls(pv, ids, msk)
                # ABLATION: lambda_cap = 0  ->  L = L_cls only
                loss   = LAMBDA_CLS * crit_cls(logits, lbl)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            logits = model.forward_cls(pv, ids, msk)
            loss   = LAMBDA_CLS * crit_cls(logits, lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        tl += loss.item() * pv.size(0)
        nc += (logits.argmax(1) == lbl).sum().item()
        nt += pv.size(0)
    return tl / nt, nc / nt


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        pv  = batch["pixel_values"].to(DEVICE)
        ids = batch["input_ids"].to(DEVICE)
        msk = batch["attention_mask"].to(DEVICE)
        logits = model.forward_cls(pv, ids, msk)
        preds.extend(logits.argmax(1).cpu().numpy())
        trues.extend(batch["labels"].numpy())
    return np.array(trues), np.array(preds)


# ---------- Main -------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs",     type=int,   default=EPOCHS)
    ap.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    ap.add_argument("--lr",         type=float, default=LR)
    ap.add_argument("--seed",       type=int,   default=RANDOM_SEED)
    ap.add_argument("--lora_r",     type=int,   default=8)
    ap.add_argument("--norm",       type=str,   default="vit", choices=["vit", "imagenet"])
    ap.add_argument("--include_decoder", action="store_true",
                    help="Include unused caption decoder (legacy checkpoint compat only).")
    ap.add_argument("--legacy_split", action="store_true",
                    help="Use legacy random split instead of grouped split.")
    ap.add_argument("--no_amp",     action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    use_amp = (not args.no_amp) and (DEVICE.type == "cuda")
    scaler  = torch.amp.GradScaler("cuda") if use_amp else None

    print(f"\n{'='*62}")
    print(f"  DRISHTI-Bn -- CLS-Only (Grouped Split, Q2 Clean)")
    print(f"  Norm: {args.norm} | LoRA r={args.lora_r} | Decoder={args.include_decoder}")
    print(f"  Device: {DEVICE} | Seed: {args.seed} | AMP: {use_amp}")
    print(f"{'='*62}\n")

    print("[+] Loading tokenizer (csebuetnlp/banglabert)...")
    tokenizer = AutoTokenizer.from_pretrained(BERT_ID)

    dataset = MultimodalDataset(CSV_PATH, IMG_DIR, tokenizer, norm=args.norm)
    tr_i, vl_i, ts_i = get_split_indices(
        CSV_PATH, rs=args.seed, use_grouped=not args.legacy_split
    )
    print(f"[+] Split: Train={len(tr_i)} | Val={len(vl_i)} | Test={len(ts_i)}")

    g = torch.Generator(); g.manual_seed(args.seed)
    tr_ld = DataLoader(Subset(dataset, tr_i), batch_size=args.batch_size,
                       shuffle=True, num_workers=2, pin_memory=True,
                       worker_init_fn=seed_worker, generator=g)
    vl_ld = DataLoader(Subset(dataset, vl_i), batch_size=args.batch_size,
                       shuffle=False, num_workers=2, pin_memory=True)
    ts_ld = DataLoader(Subset(dataset, ts_i), batch_size=args.batch_size,
                       shuffle=False, num_workers=2, pin_memory=True)

    model    = DisasterNetAblation(
        num_classes=3, lora_r=args.lora_r, lora_alpha=2 * args.lora_r,
        include_decoder=args.include_decoder
    ).to(DEVICE)
    crit_cls = nn.CrossEntropyLoss()
    opt      = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01
    )
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_f1, best_ep, best_st = 0.0, 0, None
    print(f"\n[+] Training {args.epochs} epochs (λ_cap=0, AMP={use_amp})...\n")

    for ep in range(1, args.epochs + 1):
        loss, acc = train_epoch(model, tr_ld, opt, crit_cls, scaler)
        sch.step()
        vt, vp = evaluate(model, vl_ld)
        vf1 = f1_score(vt, vp, average="macro", zero_division=0) * 100
        print(f"  Epoch {ep:02d}/{args.epochs} | "
              f"Loss={loss:.4f} | Train Acc={acc*100:.2f}% | "
              f"Val Macro-F1={vf1:.2f}%")
        if vf1 > best_f1:
            best_f1, best_ep = vf1, ep
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_st, "best_cls_only.pt")
            print(f"     → Checkpoint saved: best_cls_only.pt (Val F1={vf1:.2f}%)")  

    print(f"\n[+] Best checkpoint: Epoch {best_ep} (Val Macro-F1={best_f1:.2f}%)")
    model.load_state_dict(best_st); model.to(DEVICE)
    tt, tp = evaluate(model, ts_ld)
    f1 = report(tt, tp, title=f"CLS-Only (seed={args.seed}, norm={args.norm})")
    print(f"\n[+] Final Grouped-Split Test Macro F1: {f1:.2f}%\n")


if __name__ == "__main__":
    main()
