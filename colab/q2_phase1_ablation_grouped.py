# =====================================================================
# DRISHTI-Bn Q2 Upgrade — Phase 1: Confounder Removal & Leakage-Free Ablation
# Runtime: Google Colab GPU (T4 16 GB). Total ~2.0-2.5 h across 24 runs.
# Resume-safe: completed (config_id, seed) runs with saved logits are skipped.
# ---------------------------------------------------------------------
# Runs 8 configurations x 3 seeds (42, 123, 2024) on grouped_split.csv:
#   1. vit_lora_r8_vitnorm   : ViT-Base + LoRA r=8 (Image-Only, ViT 0.5/0.5 norm)
#   2. vit_lora_r8_imagenet  : ViT-Base + LoRA r=8 (Image-Only, legacy ImageNet norm)
#   3. mm_lora_r8_vitnorm    : ViT + BanglaBERT + LoRA r=8 (clean CLS-Only, no decoder)
#   4. vit_nolora_head       : ViT-Base frozen + MLP head (No-LoRA)
#   5. vit_lora_r4           : ViT-Base + LoRA r=4 (Image-Only)
#   6. vit_lora_r16          : ViT-Base + LoRA r=16 (Image-Only)
#   7. banglabert_only       : BanglaBERT + LoRA r=8 (Text-Only)
#   8. vit_full_ft           : ViT-Base full fine-tune (lr=2e-5)
# =====================================================================

import argparse
import gc
import glob
import importlib.metadata as md
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

# ---- 0. Colab env fix: remove incompatible torchao < 0.16 before importing peft
try:
    _tv = md.version("torchao")
    if tuple(int(x) for x in _tv.split(".")[:2]) < (0, 16):
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
        print(f"[+] Removed incompatible torchao {_tv}")
        if "peft" in sys.modules:
            raise SystemExit(
                ">>> peft was already imported in this session. "
                "Runtime -> Restart session, then run this cell again. <<<"
            )
except md.PackageNotFoundError:
    pass


def parse_args():
    ap = argparse.ArgumentParser(description="DRISHTI-Bn Q2 Phase 1 Ablation Runner")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/DisasterNet")
    ap.add_argument("--repo-dir", default="/content/DRISHTI-Bn")
    ap.add_argument("--data-dir", default="/content/data/processed")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--configs", nargs="+", default=None, help="Optional subset of config_ids")
    return ap.parse_args()


def setup_environment(args):
    """Mount Drive (when in Colab), sync repo, and extract processed.zip locally."""
    if os.path.isdir("/content") and not os.path.ismount("/content/drive"):
        try:
            from google.colab import drive
            drive.mount("/content/drive")
        except ImportError:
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

    csv_path = os.path.join(args.data_dir, "master_dataset_translated.csv")
    if not os.path.exists(csv_path):
        parent_data = os.path.dirname(args.data_dir)
        os.makedirs(parent_data, exist_ok=True)
        zips = glob.glob(f"{args.drive_root}/**/processed*.zip", recursive=True)
        csvs = glob.glob(f"{args.drive_root}/**/processed/master_dataset_translated.csv", recursive=True)
        if zips:
            print(f"[+] Unzipping {zips[0]} -> {parent_data}")
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(parent_data)
        elif csvs:
            print(f"[+] Copying {os.path.dirname(csvs[0])} -> {args.data_dir}")
            shutil.copytree(os.path.dirname(csvs[0]), args.data_dir, dirs_exist_ok=True)
        else:
            raise FileNotFoundError(
                f"Dataset not found under {args.drive_root}. Upload processed.zip first."
            )
    return csv_path


CONFIGS = [
    dict(config_id="vit_lora_r8_vitnorm", label="ViT-Base + LoRA r=8 (Image-Only, ViT norm)",
         modality="image", norm="vit", lora_r=8, use_lora=True, full_ft=False, lr=1e-4, save_s42=True),
    dict(config_id="vit_lora_r8_imagenet", label="ViT-Base + LoRA r=8 (Image-Only, ImageNet norm)",
         modality="image", norm="imagenet", lora_r=8, use_lora=True, full_ft=False, lr=1e-4, save_s42=False),
    dict(config_id="mm_lora_r8_vitnorm", label="DRISHTI-Bn CLS-Only (Image+Text, LoRA r=8, clean)",
         modality="multimodal", norm="vit", lora_r=8, use_lora=True, full_ft=False, lr=1e-4, save_s42=True),
    dict(config_id="vit_nolora_head", label="ViT-Base Frozen + Head-Only (No-LoRA)",
         modality="image", norm="vit", lora_r=0, use_lora=False, full_ft=False, lr=1e-4, save_s42=False),
    dict(config_id="vit_lora_r4", label="ViT-Base + LoRA r=4 (Image-Only)",
         modality="image", norm="vit", lora_r=4, use_lora=True, full_ft=False, lr=1e-4, save_s42=False),
    dict(config_id="vit_lora_r16", label="ViT-Base + LoRA r=16 (Image-Only)",
         modality="image", norm="vit", lora_r=16, use_lora=True, full_ft=False, lr=1e-4, save_s42=False),
    dict(config_id="banglabert_only", label="BanglaBERT + LoRA r=8 (Text-Only)",
         modality="text", norm="none", lora_r=8, use_lora=True, full_ft=False, lr=1e-4, save_s42=False),
    dict(config_id="vit_full_ft", label="ViT-Base Full Fine-Tune (Image-Only)",
         modality="image", norm="vit", lora_r=0, use_lora=False, full_ft=True, lr=2e-5, save_s42=False),
]


def main():
    args = parse_args()
    csv_path = setup_environment(args)

    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoTokenizer

    import cls_only_ablation as C
    import data_loader as DL
    from q2_ablation_models import (
        BanglaBERTTextClassifier,
        ViTImageClassifier,
        compute_ece,
        count_parameters,
        measure_latency_ms,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Switch Colab runtime to GPU (T4 16 GB) before running."
    C.DEVICE = device

    out_dir = os.path.join(args.drive_root, "results", "q2_upgrade", "phase1")
    logits_dir = os.path.join(out_dir, "logits")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    results_csv = os.path.join(out_dir, "q2_phase1_ablation_summary.csv")
    os.makedirs(logits_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Verify grouped split integrity
    df = pd.read_csv(csv_path)
    missing = [p for p in df.image_path if not os.path.exists(os.path.join(args.data_dir, p))]
    assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"

    split_csv = os.path.join(args.repo_dir, "results", "defense_fixes", "phase3", "grouped_split.csv")
    sdf = pd.read_csv(split_csv)
    assert (sdf.image_path.values == df.image_path.values).all(), "Dataset row order mismatch vs grouped_split.csv"
    train_idx, val_idx, test_idx = DL.get_grouped_split_indices(split_csv)
    print(f"[+] Verified grouped split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} (0 overlap)")

    tokenizer = AutoTokenizer.from_pretrained(C.BERT_ID)

    def build_loaders(norm, seed):
        ds_norm = "vit" if norm == "none" else norm
        ds = C.MultimodalDataset(csv_path, args.data_dir, tokenizer, norm=ds_norm)
        g = torch.Generator()
        g.manual_seed(seed)
        kw = dict(num_workers=2, pin_memory=True)
        tr = DataLoader(Subset(ds, train_idx), batch_size=args.batch_size, shuffle=True,
                        worker_init_fn=C.seed_worker, generator=g, **kw)
        va = DataLoader(Subset(ds, val_idx), batch_size=args.batch_size, shuffle=False, **kw)
        te = DataLoader(Subset(ds, test_idx), batch_size=args.batch_size, shuffle=False, **kw)
        return tr, va, te

    def build_model(cfg):
        m = cfg["modality"]
        if m == "image":
            return ViTImageClassifier(
                num_classes=3,
                use_lora=cfg["use_lora"],
                lora_r=max(cfg["lora_r"], 1),
                lora_alpha=max(2 * cfg["lora_r"], 2),
                full_finetune=cfg["full_ft"],
                train_pooler=False,
            )
        if m == "multimodal":
            return C.DisasterNetAblation(
                num_classes=3,
                lora_r=cfg["lora_r"],
                lora_alpha=2 * cfg["lora_r"],
                use_lora=cfg["use_lora"],
                train_pooler=False,
                include_decoder=False,
            )
        if m == "text":
            return BanglaBERTTextClassifier(
                num_classes=3,
                use_lora=cfg["use_lora"],
                lora_r=cfg["lora_r"],
                lora_alpha=2 * cfg["lora_r"],
            )
        raise ValueError(f"Unknown modality: {m}")

    def forward_batch(model, batch, modality):
        if modality == "image":
            return model(batch["pixel_values"].to(device))
        if modality == "text":
            return model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        return model.forward_cls(
            batch["pixel_values"].to(device),
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )

    @torch.no_grad()
    def eval_with_logits(model, loader, modality):
        model.eval()
        all_logits, all_labels = [], []
        for batch in loader:
            logits = forward_batch(model, batch, modality)
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(batch["labels"].numpy())
        logits_arr = np.concatenate(all_logits, axis=0)
        labels_arr = np.concatenate(all_labels, axis=0)
        preds_arr = logits_arr.argmax(axis=1)
        return labels_arr, preds_arr, logits_arr

    def completed_keys():
        if not os.path.exists(results_csv):
            return set()
        rdf = pd.read_csv(results_csv)
        done = set()
        for cid, sd in zip(rdf["config_id"], rdf["seed"]):
            npz = os.path.join(logits_dir, f"{cid}_s{int(sd)}.npz")
            if os.path.exists(npz):
                done.add((str(cid), int(sd)))
        return done

    selected_cfgs = [c for c in CONFIGS if args.configs is None or c["config_id"] in args.configs]

    for cfg in selected_cfgs:
        cid = cfg["config_id"]
        for seed in args.seeds:
            if (cid, seed) in completed_keys():
                print(f"[SKIP] {cid} seed={seed} already complete.")
                continue

            print(f"\n===== Running {cid} | seed={seed} =====")
            C.set_seed(seed)
            tr_ld, va_ld, te_ld = build_loaders(cfg["norm"], seed)
            model = build_model(cfg).to(device)
            trainable_p, total_p = count_parameters(model)

            opt = optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=cfg["lr"], weight_decay=0.01,
            )
            sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
            scaler = torch.amp.GradScaler("cuda")
            crit = nn.CrossEntropyLoss()

            torch.cuda.reset_peak_memory_stats(device)
            t_start = time.time()
            epoch_times = []
            best_vf1, best_ep, best_st = -1.0, 0, None

            for ep in range(1, args.epochs + 1):
                ep_t0 = time.time()
                model.train()
                run_loss, n_corr, n_tot = 0.0, 0, 0
                for batch in tr_ld:
                    lbl = batch["labels"].to(device)
                    opt.zero_grad()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits = forward_batch(model, batch, cfg["modality"])
                        loss = crit(logits, lbl)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    bs_cur = lbl.size(0)
                    run_loss += loss.item() * bs_cur
                    n_corr += (logits.argmax(1) == lbl).sum().item()
                    n_tot += bs_cur

                sch.step()
                epoch_times.append(time.time() - ep_t0)

                vt, vp, _ = eval_with_logits(model, va_ld, cfg["modality"])
                vf1 = f1_score(vt, vp, average="macro", zero_division=0) * 100.0
                print(
                    f"  [{cid} s{seed}] ep {ep:02d}/{args.epochs} | "
                    f"loss={run_loss/n_tot:.4f} | tr_acc={100*n_corr/n_tot:.1f}% | val_F1={vf1:.2f}%"
                )
                if vf1 > best_vf1:
                    best_vf1, best_ep = vf1, ep
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            total_minutes = (time.time() - t_start) / 60.0
            avg_epoch_sec = float(np.mean(epoch_times))

            model.load_state_dict(best_st)
            model.to(device).eval()

            _, _, val_logits = eval_with_logits(model, va_ld, cfg["modality"])
            yt, yp, test_logits = eval_with_logits(model, te_ld, cfg["modality"])
            test_probs = F.softmax(torch.from_numpy(test_logits), dim=1).numpy()
            test_ece = compute_ece(test_probs, yt, n_bins=10)

            # Single-sample inference latency
            sample_pv = torch.randn(1, 3, 224, 224, device=device)
            sample_ids = torch.ones((1, C.MAX_LEN), dtype=torch.long, device=device)
            sample_msk = torch.ones((1, C.MAX_LEN), dtype=torch.long, device=device)
            if cfg["modality"] == "image":
                lat_fn = lambda: model(sample_pv)
            elif cfg["modality"] == "text":
                lat_fn = lambda: model(sample_ids, sample_msk)
            else:
                lat_fn = lambda: model.forward_cls(sample_pv, sample_ids, sample_msk)
            latency_ms = measure_latency_ms(lat_fn, device, n_warmup=10, n_iters=50)

            # Save logits (.npz) and optional seed-42 checkpoint
            npz_path = os.path.join(logits_dir, f"{cid}_s{seed}.npz")
            np.savez(
                npz_path,
                val_logits=val_logits,
                val_labels=df.iloc[val_idx]["macro_label"].map(C.LABEL_MAP).values,
                val_indices=np.array(val_idx, dtype=np.int64),
                test_logits=test_logits,
                test_labels=yt.astype(np.int64),
                test_indices=np.array(test_idx, dtype=np.int64),
            )
            if cfg["save_s42"] and seed == 42:
                ckpt_path = os.path.join(ckpt_dir, f"{cid}_s42.pt")
                torch.save(best_st, ckpt_path)
                print(f"  [+] Saved checkpoint: {ckpt_path}")

            pf1 = f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0) * 100.0
            row = dict(
                config_id=cid,
                model_label=cfg["label"],
                modality=cfg["modality"],
                norm=cfg["norm"],
                lora_r=cfg["lora_r"],
                lr=cfg["lr"],
                seed=seed,
                macro_f1=f1_score(yt, yp, average="macro", zero_division=0) * 100.0,
                macro_p=precision_score(yt, yp, average="macro", zero_division=0) * 100.0,
                macro_r=recall_score(yt, yp, average="macro", zero_division=0) * 100.0,
                accuracy=(yt == yp).mean() * 100.0,
                f1_severe=pf1[0],
                f1_human=pf1[1],
                f1_affected=pf1[2],
                test_ece=test_ece,
                best_epoch=best_ep,
                val_macro_f1=best_vf1,
                trainable_params=trainable_p,
                total_params=total_p,
                peak_vram_gb=round(peak_vram_gb, 3),
                avg_epoch_sec=round(avg_epoch_sec, 1),
                total_minutes=round(total_minutes, 2),
                latency_ms_per_img=round(latency_ms, 2),
                confusion=json.dumps(confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist()),
            )
            new_row_df = pd.DataFrame([row])
            if os.path.exists(results_csv):
                prev = pd.read_csv(results_csv)
                prev = prev[~((prev["config_id"] == cid) & (prev["seed"] == seed))]
                out_df = pd.concat([prev, new_row_df], ignore_index=True)
            else:
                out_df = new_row_df
            out_df.to_csv(results_csv, index=False)

            print(
                f"  ==> {cid} s{seed}: Macro F1={row['macro_f1']:.2f}% "
                f"(SD {pf1[0]:.1f} | HR {pf1[1]:.1f} | AP {pf1[2]:.1f}) | "
                f"ECE={test_ece:.2f}% | VRAM={peak_vram_gb:.2f}GB | {latency_ms:.2f}ms/img"
            )

            del model, opt, sch, scaler, best_st, tr_ld, va_ld, te_ld
            gc.collect()
            torch.cuda.empty_cache()

    # ---- Final Summary Print ------------------------------------------
    if not os.path.exists(results_csv):
        print("[!] No results found.")
        return

    res = pd.read_csv(results_csv)
    print("\n" + "=" * 78)
    print("=== Q2 PHASE 1 FINAL SUMMARY === (grouped split, test n = %d)" % len(test_idx))
    print("=" * 78)
    for cid in [c["config_id"] for c in CONFIGS]:
        sub = res[res["config_id"] == cid]
        if sub.empty:
            continue
        mf1_m, mf1_s = sub["macro_f1"].mean(), sub["macro_f1"].std(ddof=1) if len(sub) > 1 else 0.0
        ap_m, ap_s = sub["f1_affected"].mean(), sub["f1_affected"].std(ddof=1) if len(sub) > 1 else 0.0
        ece_m = sub["test_ece"].mean()
        tp = int(sub["trainable_params"].iloc[0])
        vram = sub["peak_vram_gb"].mean()
        lat = sub["latency_ms_per_img"].mean()
        print(
            f"  {cid:<22} | seeds={len(sub)} | MacroF1={mf1_m:5.2f}±{mf1_s:4.2f}% | "
            f"AP={ap_m:5.2f}±{ap_s:4.2f}% | ECE={ece_m:4.2f}% | "
            f"Params={tp:>10,} | VRAM={vram:4.2f}GB | {lat:5.2f}ms"
        )

    def _mean(name):
        s = res.loc[res["config_id"] == name, "macro_f1"]
        return float(s.mean()) if len(s) else None

    img_v = _mean("vit_lora_r8_vitnorm")
    img_i = _mean("vit_lora_r8_imagenet")
    mm_v = _mean("mm_lora_r8_vitnorm")
    print("\nKey Diagnostics:")
    if mm_v is not None and img_v is not None:
        print(f"  Confounder Delta (MM LoRA - Image-Only LoRA): {mm_v - img_v:+.2f} pp")
    if img_v is not None and img_i is not None:
        print(f"  Normalization Delta (ViT 0.5/0.5 - ImageNet): {img_v - img_i:+.2f} pp")

    print("\n--- q2_phase1_ablation_summary.csv ---")
    print(res.to_csv(index=False))
    print(f"Saved results in: {out_dir}")


if __name__ == "__main__":
    main()
