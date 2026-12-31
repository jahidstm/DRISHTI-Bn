"""
DRISHTI-Bn Q2 Upgrade — Phase 3: Cross-Disaster Generalization & Bengali Captioning Diagnostic
==============================================================================================
Runs on a single 16 GB T4 GPU (Google Colab OR Kaggle GPU T4 x2) and is resume-safe.

Part A — Zero-Shot Cross-Disaster Generalization (Unseen Wildfires + Earthquakes):
  Evaluates Phase 2 seed-42 checkpoints + CLIP zero-shot baselines on the dHash-deduplicated
  unseen CrisisMMD cross-event benchmark (cross_event_test.csv):
    1. clip_lora_r8          (CLIP ViT-B/16 + LoRA r=8 — primary Phase 2 model)
    2. vit_lora_r8_aug_wce   (ViT-Base-in21k + LoRA r=8 + Aug + Sqrt-WCE — best ECE)
    3. convnext_base         (ConvNeXt-Base ImageNet-22k Full FT)
    4. swin_base             (Swin-Base ImageNet-22k Full FT)
    5. crisisvit_vit_large   (ViT-Large last 4 blocks + pooler)
    6. clip_zeroshot_flood   (CLIP zero-shot with Phase 2A flood/storm prompts)
    7. clip_zeroshot_general (CLIP zero-shot with disaster-agnostic wildfire/quake/flood prompts)

Part B — Bengali Captioning Diagnostic Ablation (Grouped Split, n = 375 test):
  1. v3_raw_tweets          : Existing Multi-Task v3 outputs (results/defense_fixes/phase3b/)
  2. cleaned_tweet_decoder  : Retrains the 3-layer Transformer decoder on URL/RT/@/#-cleaned
                              Bengali tweets (tests if tweet cleaning fixes caption grounding)
  3. blip_large_nllb_bn     : Open VLM (Salesforce/blip-image-captioning-large) + Open NMT
                              (facebook/nllb-200-distilled-600M, eng_Latn -> ben_Beng)
  4. Reference baselines    : Random train tweet & Constant train tweet
  Metrics: sacreBLEU (BLEU, BLEU-1..4, chrF, chrF++), multilingual BERTScore-F1, Diversity
           (unique, distinct-1/2, top-1 share), Boilerplate leak %, and English CLIPScore
           (visual grounding of BLIP captions vs original CrisisMMD tweets).

Outputs (under <drive-root>/results/q2_upgrade/phase3/):
  - cross_event_summary.csv
  - cross_event_per_event.csv
  - logits/cross_event_<model_id>.npz
  - caption_diag_metrics.csv
  - caption_diag_clipscore.csv
  - caption_diag_per_sample.csv
"""

import argparse
import glob
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile


def _ensure_packages():
    # Remove torchao if incompatible with Colab/Kaggle PyTorch+Transformers
    try:
        import torchao  # noqa: F401
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
            check=False,
        )
        print("[+] Removed incompatible torchao")
    except Exception:
        pass
    for pkg, imp in [
        ("peft", "peft"),
        ("sacrebleu", "sacrebleu"),
        ("bert-score", "bert_score"),
        ("sentencepiece", "sentencepiece"),
    ]:
        try:
            __import__(imp)
        except ImportError:
            print(f"[+] Installing {pkg} ...")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", pkg], check=True
            )


def parse_args():
    ap = argparse.ArgumentParser(description="DRISHTI-Bn Q2 Phase 3 Runner")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/DisasterNet")
    ap.add_argument("--repo-dir", default="/content/DRISHTI-Bn")
    ap.add_argument("--data-dir", default="/content/data/processed")
    ap.add_argument("--cross-dir", default="/content/data/cross_event")
    ap.add_argument(
        "--ckpt-dir",
        default=None,
        help="Directory holding Phase 2 *_s42.pt checkpoints (defaults to <drive-root>/results/q2_upgrade/phase2/checkpoints)",
    )
    ap.add_argument("--cap-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-cross", action="store_true")
    ap.add_argument("--skip-caption", action="store_true")
    return ap.parse_args()


def setup_environment(args):
    _ensure_packages()
    if os.path.exists("/var/colab/hostname") and not os.path.ismount("/content/drive"):
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except (ImportError, NotImplementedError):
            pass

    if os.path.isdir(os.path.join(args.repo_dir, ".git")):
        subprocess.run(["git", "-C", args.repo_dir, "pull", "--ff-only", "-q"], check=True)
    else:
        subprocess.run(
            ["git", "clone", "-q", "https://github.com/jahidstm/DRISHTI-Bn.git", args.repo_dir],
            check=True,
        )

    src_dir = os.path.join(args.repo_dir, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    commit = subprocess.run(
        ["git", "-C", args.repo_dir, "log", "--oneline", "-1"],
        capture_output=True, text=True,
    ).stdout.strip()
    print(f"[+] Repo ready: {commit}")

    # Ensure processed dataset (for Part B)
    proc_csv = os.path.join(args.data_dir, "master_dataset_translated.csv")
    if not args.skip_caption and not os.path.exists(proc_csv):
        parent_data = os.path.dirname(args.data_dir)
        os.makedirs(parent_data, exist_ok=True)
        zips = glob.glob(f"{args.drive_root}/**/processed*.zip", recursive=True)
        csvs = glob.glob(f"{args.drive_root}/**/processed/master_dataset_translated.csv", recursive=True)
        if zips:
            print(f"[+] Unzipping {zips[0]} -> {parent_data}")
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(parent_data)
        elif csvs:
            shutil.copytree(os.path.dirname(csvs[0]), args.data_dir, dirs_exist_ok=True)
        else:
            raise FileNotFoundError(f"Processed dataset not found under {args.drive_root}")

    # Ensure cross-event dataset (for Part A)
    cross_csv = os.path.join(args.cross_dir, "cross_event_test.csv")
    if not args.skip_cross and not os.path.exists(cross_csv):
        os.makedirs(args.cross_dir, exist_ok=True)
        zips = glob.glob(f"{args.drive_root}/**/cross_event*.zip", recursive=True)
        if zips:
            print(f"[+] Unzipping {zips[0]} -> {args.cross_dir}")
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(args.cross_dir)
        else:
            # Also check Kaggle input if running on Kaggle
            kz = glob.glob("/kaggle/input/**/cross_event_test.csv", recursive=True)
            if kz:
                args.cross_dir = os.path.dirname(kz[0])
                cross_csv = kz[0]
            else:
                raise FileNotFoundError(
                    f"cross_event_q2.zip / cross_event_test.csv not found under {args.drive_root} or /kaggle/input."
                )

    return proc_csv, cross_csv


URL_RE = re.compile(
    r"h\s*t\s*t\s*p\s*s?\s*:\s*/\s*/\s*\S+|https?\s*:?\s*/?\s*/?\s*t\s*\.\s*co\s*/\s*\S+|t\s*\.\s*co\s*/\s*\S+|https?"
)


def clean_tweet(s):
    s = URL_RE.sub(" ", str(s))
    s = re.sub(r"\bRT\b|আরটি", " ", s)
    s = re.sub(r"@\s*\w+", " ", s)
    s = s.replace("#", " ")
    return re.sub(r"\s+", " ", s).strip()


CLIP_PROMPTS_GENERAL = [
    [
        "a photo of severe building, house, road, or vehicle damage after an earthquake, wildfire, or flood",
        "destroyed infrastructure, burned buildings, collapsed walls, or fallen rubble after a natural disaster",
        "severe structural destruction, charred structures, or damaged streets from a disaster",
    ],
    [
        "a photo of rescue workers, firefighters, soldiers, or volunteers helping people after a disaster",
        "humanitarian relief distribution, donated aid supplies, or emergency rescue operations",
        "first responders and emergency teams evacuating or assisting disaster victims",
    ],
    [
        "a photo of stranded, displaced, or injured disaster victims needing humanitarian assistance",
        "civilians, families, or crowds displaced by an earthquake, wildfire, or flood",
        "affected people seeking shelter or suffering in the aftermath of a natural disaster",
    ],
]


def bootstrap_macro_f1_ci(y_true, y_pred, n_boot=2000, seed=42):
    import numpy as np

    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    yb, pb = y[idx], p[idx]
    f1s = []
    for c in range(3):
        tp = np.sum((yb == c) & (pb == c), axis=1)
        fp = np.sum((yb != c) & (pb == c), axis=1)
        fn = np.sum((yb == c) & (pb != c), axis=1)
        denom = 2 * tp + fp + fn
        f1s.append(np.where(denom > 0, 2 * tp / denom, 0.0))
    mf1 = np.stack(f1s, axis=1).mean(axis=1) * 100.0
    lo, hi = np.percentile(mf1, [2.5, 97.5])
    return float(lo), float(hi)


def eval_predictions(logits, labels):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    from q2_ablation_models import compute_ece

    preds = logits.argmax(axis=1)
    mf1 = f1_score(labels, preds, average="macro", zero_division=0) * 100.0
    per_c = f1_score(labels, preds, average=None, labels=[0, 1, 2], zero_division=0) * 100.0
    ci_lo, ci_hi = bootstrap_macro_f1_ci(labels, preds)
    logits_s = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits_s) / np.exp(logits_s).sum(axis=1, keepdims=True)
    return {
        "n": int(len(labels)),
        "macro_f1": round(mf1, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "macro_p": round(precision_score(labels, preds, average="macro", zero_division=0) * 100.0, 4),
        "macro_r": round(recall_score(labels, preds, average="macro", zero_division=0) * 100.0, 4),
        "accuracy": round(accuracy_score(labels, preds) * 100.0, 4),
        "f1_severe": round(float(per_c[0]), 4),
        "f1_human": round(float(per_c[1]), 4),
        "f1_affected": round(float(per_c[2]), 4),
        "ece": round(float(compute_ece(probs, labels)), 4),
        "confusion": str(confusion_matrix(labels, preds, labels=[0, 1, 2]).tolist()),
    }


def run_part_a_cross_event(args, cross_csv, out_dir, device):
    import gc
    import numpy as np
    import pandas as pd
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import CLIPModel, CLIPProcessor

    from q2_ablation_models import ViTImageClassifier
    from q2_modern_models import (
        CLIP_PROMPTS,
        CLIPVisionLoRAClassifier,
        ConvNeXtClassifier,
        CrisisViTLargeClassifier,
        SwinClassifier,
        build_transforms,
    )

    logits_dir = os.path.join(out_dir, "logits")
    os.makedirs(logits_dir, exist_ok=True)
    sum_csv = os.path.join(out_dir, "cross_event_summary.csv")
    ev_csv = os.path.join(out_dir, "cross_event_per_event.csv")

    ckpt_dir = args.ckpt_dir or os.path.join(args.drive_root, "results", "q2_upgrade", "phase2", "checkpoints")
    df = pd.read_csv(cross_csv)
    labels = df["label_id"].values.astype(np.int64)
    events = df["event"].values.astype(str)
    img_paths = [os.path.join(args.cross_dir, p) for p in df["image_path"].values]
    print(f"\n================ PART A: CROSS-DISASTER EVAL (n={len(df)}) ================")
    print(f"[+] Checkpoints dir: {ckpt_dir}")

    class CrossImageDS(Dataset):
        def __init__(self, paths, lbls, tfm):
            self.paths = paths
            self.lbls = lbls
            self.tfm = tfm

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            im = Image.open(self.paths[i]).convert("RGB")
            return self.tfm(im), int(self.lbls[i])

    def _find_ckpt(fname):
        candidates = [
            os.path.join(ckpt_dir, fname),
            *glob.glob(f"/kaggle/input/**/{fname}", recursive=True),
            *glob.glob(f"{args.drive_root}/**/{fname}", recursive=True),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return None

    MODEL_SPECS = [
        ("clip_lora_r8", "CLIP ViT-B/16 + LoRA r=8 (Phase 2 Best)", "clip", "clip_lora_r8_s42.pt",
         lambda: CLIPVisionLoRAClassifier(num_classes=3, lora_r=8, lora_alpha=16, use_lora=True)),
        ("vit_lora_r8_aug_wce", "ViT-Base-in21k + LoRA r=8 + Aug + WCE (Best ECE)", "vit", "vit_lora_r8_aug_wce_s42.pt",
         lambda: ViTImageClassifier(num_classes=3, use_lora=True, lora_r=8, lora_alpha=16)),
        ("convnext_base", "ConvNeXt-Base (Full FT)", "imagenet", "convnext_base_s42.pt",
         lambda: ConvNeXtClassifier(num_classes=3, full_finetune=True)),
        ("swin_base", "Swin-Base (Full FT)", "imagenet", "swin_base_s42.pt",
         lambda: SwinClassifier(num_classes=3, full_finetune=True)),
        ("crisisvit_vit_large", "CrisisViT-style (ViT-Large, last 4 blocks)", "vit", "crisisvit_vit_large_s42.pt",
         lambda: CrisisViTLargeClassifier(num_classes=3)),
    ]

    summary_rows = []
    event_rows = []

    def record_model(mid, mlabel, logits):
        np.savez_compressed(
            os.path.join(logits_dir, f"cross_event_{mid}.npz"),
            logits=logits.astype(np.float32),
            labels=labels,
            events=events,
        )
        ov = eval_predictions(logits, labels)
        ov_row = {"model_id": mid, "model_label": mlabel, "event": "ALL_UNSEEN", **ov}
        summary_rows.append(ov_row)
        print(
            f"  ==> {mid:22s} | ALL MacroF1={ov['macro_f1']:.2f}% [{ov['ci95_lo']:.1f}, {ov['ci95_hi']:.1f}] "
            f"(SD {ov['f1_severe']:.1f} | HR {ov['f1_human']:.1f} | AP {ov['f1_affected']:.1f}) | ECE={ov['ece']:.2f}%"
        )
        for ev in sorted(set(events)):
            mask = events == ev
            ev_m = eval_predictions(logits[mask], labels[mask])
            event_rows.append({"model_id": mid, "model_label": mlabel, "event": ev, **ev_m})
            print(
                f"      - {ev:22s} (n={ev_m['n']:3d}): MacroF1={ev_m['macro_f1']:.2f}% "
                f"(SD {ev_m['f1_severe']:.1f} | HR {ev_m['f1_human']:.1f} | AP {ev_m['f1_affected']:.1f})"
            )

    # 1. Supervised Phase 2 checkpoints
    for mid, mlabel, norm, ckpt_name, builder in MODEL_SPECS:
        npz_p = os.path.join(logits_dir, f"cross_event_{mid}.npz")
        if os.path.exists(npz_p):
            print(f"[SKIP/LOAD] {mid} already evaluated.")
            d_npz = np.load(npz_p, allow_pickle=True)
            record_model(mid, mlabel, d_npz["logits"])
            continue
        ckpt_p = _find_ckpt(ckpt_name)
        if not ckpt_p:
            print(f"[WARN] Checkpoint {ckpt_name} not found; skipping {mid}.")
            continue
        print(f"\n--- Evaluating {mid} from {ckpt_p} ---")
        model = builder().to(device)
        sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.eval()
        loader = DataLoader(
            CrossImageDS(img_paths, labels, build_transforms(norm=norm, augment=False)),
            batch_size=32, shuffle=False, num_workers=2, pin_memory=True,
        )
        all_logits = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    all_logits.append(model(xb).float().cpu().numpy())
        logits = np.concatenate(all_logits, axis=0)
        record_model(mid, mlabel, logits)
        del model, sd
        gc.collect()
        torch.cuda.empty_cache()

    # 2. CLIP Zero-Shot (Flood/Storm prompts & General Wildfire/Quake/Flood prompts)
    for mid, mlabel, prompts in [
        ("clip_zeroshot_flood", "CLIP ViT-B/16 Zero-Shot (Flood/Storm Prompts)", CLIP_PROMPTS),
        ("clip_zeroshot_general", "CLIP ViT-B/16 Zero-Shot (Disaster-Agnostic Prompts)", CLIP_PROMPTS_GENERAL),
    ]:
        npz_p = os.path.join(logits_dir, f"cross_event_{mid}.npz")
        if os.path.exists(npz_p):
            print(f"[SKIP/LOAD] {mid} already evaluated.")
            d_npz = np.load(npz_p, allow_pickle=True)
            record_model(mid, mlabel, d_npz["logits"])
            continue
        print(f"\n--- Evaluating {mid} ---")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device).eval()
        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
        with torch.no_grad():
            text_embs = []
            for cls_prompts in prompts:
                t_in = clip_proc(text=cls_prompts, return_tensors="pt", padding=True).to(device)
                t_feat = clip_model.get_text_features(**t_in)
                if not isinstance(t_feat, torch.Tensor):
                    t_feat = t_feat.pooler_output
                t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
                cls_e = t_feat.mean(dim=0)
                cls_e = cls_e / cls_e.norm()
                text_embs.append(cls_e)
            text_matrix = torch.stack(text_embs, dim=0)  # (3, D)
            logit_scale = clip_model.logit_scale.exp()

            all_logits = []
            bs = 32
            for start in range(0, len(img_paths), bs):
                ims = [Image.open(p).convert("RGB") for p in img_paths[start : start + bs]]
                i_in = clip_proc(images=ims, return_tensors="pt").to(device)
                i_feat = clip_model.get_image_features(**i_in)
                if not isinstance(i_feat, torch.Tensor):
                    i_feat = i_feat.pooler_output
                i_feat = i_feat / i_feat.norm(dim=-1, keepdim=True)
                logits_b = (logit_scale * (i_feat @ text_matrix.T)).float().cpu().numpy()
                all_logits.append(logits_b)
        logits = np.concatenate(all_logits, axis=0)
        record_model(mid, mlabel, logits)
        del clip_model, clip_proc
        gc.collect()
        torch.cuda.empty_cache()

    pd.DataFrame(summary_rows).to_csv(sum_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(event_rows).to_csv(ev_csv, index=False, encoding="utf-8-sig")
    print(f"\n[+] Saved Part A results: {sum_csv} & {ev_csv}")


def run_part_b_caption_diag(args, proc_csv, out_dir, device):
    import gc
    import numpy as np
    import pandas as pd
    import sacrebleu
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        BlipForConditionalGeneration,
        BlipProcessor,
        CLIPModel,
        CLIPProcessor,
        ViTModel,
    )

    import cls_only_ablation as C
    from model import PositionalEncoding
    from q2_modern_models import build_transforms

    print("\n================ PART B: BENGALI CAPTIONING DIAGNOSTIC ================")
    per_sample_csv = os.path.join(out_dir, "caption_diag_per_sample.csv")
    metrics_csv = os.path.join(out_dir, "caption_diag_metrics.csv")
    clipscore_csv = os.path.join(out_dir, "caption_diag_clipscore.csv")

    split_csv = os.path.join(args.repo_dir, "results", "defense_fixes", "phase3", "grouped_split.csv")
    v3_csv = os.path.join(args.repo_dir, "results", "defense_fixes", "phase3b", "phase3b_per_sample.csv")

    data_df = pd.read_csv(proc_csv)
    split_df = pd.read_csv(split_csv)
    assert (split_df.image_path.values == data_df.image_path.values).all(), "Split mismatch!"

    train_idx = np.where(split_df.split.values == "train")[0]
    val_idx = np.where(split_df.split.values == "val")[0]
    test_idx = np.where(split_df.split.values == "test")[0]

    v3_df = pd.read_csv(v3_csv, keep_default_na=False)
    assert len(v3_df) == len(test_idx) == 375

    # Load or initialize per-sample table (resume-safe!)
    if os.path.exists(per_sample_csv):
        ps_df = pd.read_csv(per_sample_csv, keep_default_na=False)
    else:
        ps_df = pd.DataFrame({
            "image_path": data_df.image_path.values[test_idx],
            "macro_label": data_df.macro_label.values[test_idx],
            "english_tweet": data_df.english_caption.fillna("").astype(str).values[test_idx],
            "bengali_tweet_raw": data_df.bengali_caption.fillna("").astype(str).values[test_idx],
            "bengali_tweet_clean": [clean_tweet(x) for x in data_df.bengali_caption.fillna("").astype(str).values[test_idx]],
            "v3_raw_tweet_model": v3_df["generated"].astype(str).values,
        })

    test_img_paths = [os.path.join(args.data_dir, p) for p in ps_df["image_path"].values]

    # ------------------------------------------------------------------
    # B1. Cleaned-Tweet Caption Decoder Ablation (ViT-Base/16 + 3-layer Decoder)
    # ------------------------------------------------------------------
    if "cleaned_tweet_decoder" not in ps_df.columns or (ps_df["cleaned_tweet_decoder"].astype(str).str.len() == 0).all():
        print("\n--- B1: Training Caption Decoder on URL/RT/@/#-Cleaned Bengali Tweets ---")
        C.set_seed(args.seed)
        tok = AutoTokenizer.from_pretrained("csebuetnlp/banglabert")
        pad_id = tok.pad_token_id
        cls_id = tok.cls_token_id
        sep_id = tok.sep_token_id
        vocab_size = tok.vocab_size

        class CleanCapDS(Dataset):
            def __init__(self, indices, tfm, filter_empty=True):
                self.items = []
                for idx in indices:
                    raw_bn = str(data_df.bengali_caption.iloc[idx] or "")
                    cln = clean_tweet(raw_bn)
                    if filter_empty and len(cln.split()) < 2:
                        continue
                    self.items.append((os.path.join(args.data_dir, data_df.image_path.iloc[idx]), cln))
                self.tfm = tfm

            def __len__(self):
                return len(self.items)

            def __getitem__(self, i):
                p, txt = self.items[i]
                im = Image.open(p).convert("RGB")
                enc = tok(txt, max_length=48, padding="max_length", truncation=True, return_tensors="pt")
                return self.tfm(im), enc["input_ids"].squeeze(0)

        class CleanCaptionDecoderModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_encoder = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
                for p in self.vision_encoder.parameters():
                    p.requires_grad = False
                self.d_model = 768
                self.decoder_embedding = nn.Embedding(vocab_size, self.d_model)
                self.pos_encoder = PositionalEncoding(self.d_model)
                dec_layer = nn.TransformerDecoderLayer(
                    d_model=self.d_model, nhead=8, dim_feedforward=2048, dropout=0.1, batch_first=True
                )
                self.caption_decoder = nn.TransformerDecoder(dec_layer, num_layers=3)
                self.vocab_projector = nn.Linear(self.d_model, vocab_size)

            def forward(self, pixel_values, input_ids):
                with torch.no_grad():
                    memory = self.vision_encoder(pixel_values=pixel_values).last_hidden_state
                sz = input_ids.size(1)
                causal = torch.triu(torch.full((sz, sz), float("-inf"), device=input_ids.device), diagonal=1)
                tgt = self.pos_encoder(self.decoder_embedding(input_ids))
                out = self.caption_decoder(tgt=tgt, memory=memory, tgt_mask=causal)
                return self.vocab_projector(out)

            @torch.no_grad()
            def beam_generate(self, pixel_values, beam_size=3, max_len=36, rep_penalty=1.2):
                memory = self.vision_encoder(pixel_values=pixel_values).last_hidden_state  # (1, 197, 768)
                beams = [([cls_id], 0.0)]
                finished = []
                for _ in range(max_len):
                    new_beams = []
                    for seq, score in beams:
                        if seq[-1] == sep_id:
                            finished.append((seq, score / (len(seq) ** 0.7)))
                            continue
                        inp = torch.tensor([seq], dtype=torch.long, device=pixel_values.device)
                        sz = inp.size(1)
                        causal = torch.triu(torch.full((sz, sz), float("-inf"), device=pixel_values.device), diagonal=1)
                        tgt = self.pos_encoder(self.decoder_embedding(inp))
                        out = self.caption_decoder(tgt=tgt, memory=memory, tgt_mask=causal)
                        logits = self.vocab_projector(out[0, -1])
                        # Repetition penalty + trigram blocking
                        for tid in set(seq):
                            logits[tid] = logits[tid] / rep_penalty if logits[tid] > 0 else logits[tid] * rep_penalty
                        if len(seq) >= 3:
                            prefix = tuple(seq[-2:])
                            for k in range(len(seq) - 2):
                                if tuple(seq[k : k + 2]) == prefix:
                                    logits[seq[k + 2]] = -1e9
                        log_probs = torch.log_softmax(logits, dim=-1)
                        topk_v, topk_i = torch.topk(log_probs, beam_size)
                        for v, idx_t in zip(topk_v.tolist(), topk_i.tolist()):
                            new_beams.append((seq + [idx_t], score + v))
                    if not new_beams:
                        break
                    new_beams.sort(key=lambda x: x[1], reverse=True)
                    beams = new_beams[:beam_size]
                if not finished:
                    finished = [(seq, score / (len(seq) ** 0.7)) for seq, score in beams]
                best_seq = max(finished, key=lambda x: x[1])[0]
                return tok.decode(best_seq, skip_special_tokens=True).strip()

        tfm_eval = build_transforms(norm="vit", augment=False)
        tr_ds = CleanCapDS(train_idx, tfm_eval, filter_empty=True)
        va_ds = CleanCapDS(val_idx, tfm_eval, filter_empty=True)
        print(f"    Cleaned caption samples: train={len(tr_ds)}/{len(train_idx)}, val={len(va_ds)}/{len(val_idx)}")
        tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        cap_model = CleanCaptionDecoderModel().to(device)
        trainable = [p for p in cap_model.parameters() if p.requires_grad]
        opt = optim.AdamW(trainable, lr=3e-4, weight_decay=0.01)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.cap_epochs)
        crit = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=0.1)
        scaler = torch.amp.GradScaler("cuda")

        best_val = 1e9
        best_sd = None
        for ep in range(1, args.cap_epochs + 1):
            cap_model.train()
            tr_loss = 0.0
            for xb, ids in tr_loader:
                xb, ids = xb.to(device, non_blocking=True), ids.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits = cap_model(xb, ids[:, :-1])
                    loss = crit(logits.reshape(-1, vocab_size), ids[:, 1:].reshape(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item()
            sched.step()

            cap_model.eval()
            va_loss = 0.0
            with torch.no_grad():
                for xb, ids in va_loader:
                    xb, ids = xb.to(device, non_blocking=True), ids.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda"):
                        logits = cap_model(xb, ids[:, :-1])
                        va_loss += crit(logits.reshape(-1, vocab_size), ids[:, 1:].reshape(-1)).item()
            va_loss /= max(len(va_loader), 1)
            print(f"    [clean_decoder] ep {ep:02d}/{args.cap_epochs} | tr_loss={tr_loss/len(tr_loader):.4f} | val_loss={va_loss:.4f}")
            if va_loss < best_val:
                best_val = va_loss
                best_sd = {k: v.cpu().clone() for k, v in cap_model.state_dict().items()}

        cap_model.load_state_dict(best_sd)
        cap_model.eval()
        print("    Generating beam-3 Bengali captions on 375 test images...")
        clean_hyps = []
        for p in test_img_paths:
            xb = tfm_eval(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
            clean_hyps.append(cap_model.beam_generate(xb, beam_size=3, max_len=36))
        ps_df["cleaned_tweet_decoder"] = clean_hyps
        ps_df.to_csv(per_sample_csv, index=False, encoding="utf-8-sig")
        del cap_model, best_sd, opt
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[SKIP] B1 cleaned_tweet_decoder already saved.")

    # ------------------------------------------------------------------
    # B2. Open VLM (BLIP-Large) + Open Bengali NMT (NLLB-200-600M)
    # ------------------------------------------------------------------
    if "blip_large_en" not in ps_df.columns or "blip_large_nllb_bn" not in ps_df.columns:
        print("\n--- B2: Open VLM (BLIP-Large) Zero-Shot Visual Captioning ---")
        blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
        blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large", torch_dtype=torch.float16
        ).to(device).eval()

        blip_en = []
        bs = 16
        for start in range(0, len(test_img_paths), bs):
            ims = [Image.open(p).convert("RGB") for p in test_img_paths[start : start + bs]]
            inp = blip_proc(images=ims, return_tensors="pt").to(device, torch.float16)
            with torch.no_grad():
                out_ids = blip_model.generate(**inp, num_beams=3, max_new_tokens=35)
            blip_en.extend([s.strip() for s in blip_proc.batch_decode(out_ids, skip_special_tokens=True)])
        ps_df["blip_large_en"] = blip_en
        print(f"    Sample BLIP-EN[0]: {blip_en[0]}")
        del blip_model, blip_proc
        gc.collect()
        torch.cuda.empty_cache()

        print("--- B2b: Translating BLIP English captions -> Bengali via NLLB-200-600M ---")
        nllb_id = "facebook/nllb-200-distilled-600M"
        nllb_tok = AutoTokenizer.from_pretrained(nllb_id, src_lang="eng_Latn")
        nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            nllb_id, torch_dtype=torch.float16
        ).to(device).eval()
        ben_id = nllb_tok.convert_tokens_to_ids("ben_Beng")

        blip_bn = []
        for start in range(0, len(blip_en), 32):
            batch_txt = blip_en[start : start + 32]
            inp = nllb_tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            with torch.no_grad():
                out_ids = nllb_model.generate(**inp, forced_bos_token_id=ben_id, num_beams=4, max_new_tokens=64)
            blip_bn.extend([s.strip() for s in nllb_tok.batch_decode(out_ids, skip_special_tokens=True)])
        ps_df["blip_large_nllb_bn"] = blip_bn
        print(f"    Sample BLIP+NLLB-BN[0]: {blip_bn[0]}")
        ps_df.to_csv(per_sample_csv, index=False, encoding="utf-8-sig")
        del nllb_model, nllb_tok
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[SKIP] B2 BLIP-Large + NLLB-200 Bengali already saved.")

    # ------------------------------------------------------------------
    # B3. Standardized Metric Audit (sacreBLEU, chrF, chrF++, BERTScore, Diversity, Boilerplate)
    # ------------------------------------------------------------------
    print("\n--- B3: Computing sacreBLEU, chrF++, Multilingual BERTScore & Diversity ---")
    from bert_score import score as bert_score_fn

    raw_refs = ps_df["bengali_tweet_raw"].astype(str).tolist()
    clean_refs = ps_df["bengali_tweet_clean"].astype(str).tolist()

    train_raw = data_df.bengali_caption.fillna("").astype(str).values[train_idx]
    train_raw = train_raw[train_raw != ""]
    rng = np.random.default_rng(42)
    rand_hyps = list(rng.choice(train_raw, size=len(raw_refs), replace=True))
    const_hyps = [pd.Series(train_raw).value_counts().index[0]] * len(raw_refs)

    systems = [
        ("v3_raw_tweets", "DRISHTI-Bn Multi-Task v3 (Raw Tweets)", ps_df["v3_raw_tweet_model"].astype(str).tolist()),
        ("cleaned_tweet_decoder", "Cleaned-Tweet Decoder (No URL/RT/@/#)", ps_df["cleaned_tweet_decoder"].astype(str).tolist()),
        ("blip_large_nllb_bn", "Open VLM (BLIP-Large + NLLB-200 Bn)", ps_df["blip_large_nllb_bn"].astype(str).tolist()),
        ("random_train_tweet", "Random Train Tweet Baseline", rand_hyps),
        ("constant_train_tweet", "Constant Frequent Train Tweet", const_hyps),
    ]

    def diversity_stats(caps):
        toks = [c.split() for c in caps]
        uni = [t for s in toks for t in s]
        bi = [tuple(s[i : i + 2]) for s in toks for i in range(len(s) - 1)]
        vc = pd.Series(caps).value_counts()
        return {
            "unique_captions": int(len(vc)),
            "top1_share_pct": round(float(vc.iloc[0] / len(caps) * 100.0), 2),
            "distinct_1": round(float(len(set(uni)) / max(len(uni), 1)), 4),
            "distinct_2": round(float(len(set(bi)) / max(len(bi), 1)), 4),
            "mean_words": round(float(np.mean([len(t) for t in toks])), 2),
        }

    def boilerplate_stats(caps):
        rate = lambda pat: round(float(np.mean([bool(re.search(pat, x)) for x in caps]) * 100.0), 2)
        return {
            "url_pct": rate(r"t\s*\.\s*co|https"),
            "rt_pct": rate(r"\bRT\b|আরটি"),
            "mention_pct": rate(r"@"),
            "hashtag_pct": rate(r"#"),
        }

    metric_rows = []
    for sys_id, sys_label, hyps in systems:
        div = diversity_stats(hyps)
        bp = boilerplate_stats(hyps)
        for cond, h_eval, r_eval in [
            ("raw", hyps, raw_refs),
            ("clean", [clean_tweet(x) for x in hyps], clean_refs),
        ]:
            sb = sacrebleu.corpus_bleu(h_eval, [r_eval], tokenize="13a")
            chrf = sacrebleu.corpus_chrf(h_eval, [r_eval]).score
            chrfpp = sacrebleu.corpus_chrf(h_eval, [r_eval], word_order=2).score
            _, _, bf1 = bert_score_fn(
                [x if x else "।" for x in h_eval],
                [x if x else "।" for x in r_eval],
                model_type="bert-base-multilingual-cased",
                device=str(device),
                batch_size=32,
                verbose=False,
            )
            row = {
                "system_id": sys_id,
                "system_label": sys_label,
                "reference_cond": cond,
                "bleu": round(float(sb.score), 3),
                "bleu1": round(float(sb.precisions[0]), 2),
                "bleu2": round(float(sb.precisions[1]), 2),
                "bleu3": round(float(sb.precisions[2]), 2),
                "bleu4": round(float(sb.precisions[3]), 2),
                "chrf": round(float(chrf), 3),
                "chrfpp": round(float(chrfpp), 3),
                "bertscore_f1": round(float(bf1.mean().item() * 100.0), 3),
                **div,
                **bp,
            }
            metric_rows.append(row)
            print(
                f"  [{sys_id:21s} | {cond:5s}] BLEU={row['bleu']:5.2f} | chrF={row['chrf']:5.2f} | "
                f"BERTScore={row['bertscore_f1']:5.2f} | uniq={div['unique_captions']}/375 | d2={div['distinct_2']:.3f}"
            )
    pd.DataFrame(metric_rows).to_csv(metrics_csv, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------
    # B4. CLIPScore Visual Grounding Audit (BLIP Visual Caption vs CrisisMMD Tweet)
    # ------------------------------------------------------------------
    print("\n--- B4: CLIPScore Visual Grounding (BLIP Visual Caption vs CrisisMMD Tweets) ---")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

    def compute_clip_sims(texts):
        sims = []
        bs = 32
        for start in range(0, len(test_img_paths), bs):
            ims = [Image.open(p).convert("RGB") for p in test_img_paths[start : start + bs]]
            txts = [t if t else "disaster photo" for t in texts[start : start + bs]]
            inp = clip_proc(text=txts, images=ims, return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            with torch.no_grad():
                out = clip_model(**inp)
                ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
                te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
                cos = (ie * te).sum(dim=-1).float().cpu().numpy()
                sims.append(cos)
        return np.concatenate(sims, axis=0)

    en_raw = ps_df["english_tweet"].astype(str).tolist()
    en_clean = [clean_tweet(x) for x in en_raw]
    en_blip = ps_df["blip_large_en"].astype(str).tolist()

    rng2 = np.random.default_rng(42)
    en_shuf = list(rng2.permutation(en_clean))

    cs_rows = []
    for name, txts in [
        ("blip_large_visual_caption", en_blip),
        ("crisismmd_english_tweet_clean", en_clean),
        ("crisismmd_english_tweet_raw", en_raw),
        ("shuffled_tweet_lower_bound", en_shuf),
    ]:
        sims = compute_clip_sims(txts)
        # Standard CLIPScore = 2.5 * max(cos, 0) * 100 (Hessel et al., 2021)
        cscore = 2.5 * np.maximum(sims, 0.0) * 100.0
        cs_rows.append({
            "text_source": name,
            "mean_cosine": round(float(sims.mean()), 4),
            "std_cosine": round(float(sims.std(ddof=1)), 4),
            "clipscore_mean": round(float(cscore.mean()), 2),
            "clipscore_std": round(float(cscore.std(ddof=1)), 2),
        })
        print(f"  [{name:30s}] Cosine={sims.mean():.4f} ± {sims.std(ddof=1):.4f} | CLIPScore={cscore.mean():.2f} ± {cscore.std(ddof=1):.2f}")
    pd.DataFrame(cs_rows).to_csv(clipscore_csv, index=False, encoding="utf-8-sig")
    print(f"\n[+] Saved Part B results: {metrics_csv}, {clipscore_csv}, {per_sample_csv}")


def main():
    t0 = time.time()
    args = parse_args()
    proc_csv, cross_csv = setup_environment(args)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Switch runtime to GPU (T4 16 GB) before running Phase 3."
    print(f"[+] GPU ready: {torch.cuda.get_device_name(0)}")

    out_dir = os.path.join(args.drive_root, "results", "q2_upgrade", "phase3")
    os.makedirs(out_dir, exist_ok=True)

    if not args.skip_cross:
        run_part_a_cross_event(args, cross_csv, out_dir, device)
    if not args.skip_caption:
        run_part_b_caption_diag(args, proc_csv, out_dir, device)

    print(f"\n[DONE] Phase 3 finished in {(time.time() - t0) / 60:.2f} minutes! Outputs in: {out_dir}")


if __name__ == "__main__":
    main()

