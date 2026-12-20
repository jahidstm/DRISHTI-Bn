# =====================================================================
# DRISHTI-Bn Q2 Upgrade — Phase 2A: Modern Vision & VLM Baselines
# Runtime: Google Colab GPU (T4 16 GB). Total ~2.0-2.5 h across 13 runs.
# Resume-safe: completed (config_id, seed) runs with saved logits are skipped.
# ---------------------------------------------------------------------
# Runs 5 modern baselines on results/defense_fixes/phase3/grouped_split.csv:
#   1. clip_zeroshot       : CLIP ViT-B/16 Zero-Shot prompt ensemble (1 eval run)
#   2. clip_lora_r8        : CLIP ViT-B/16 Vision + LoRA r=8 (3 seeds, ~691K params)
#   3. convnext_base       : ConvNeXt-Base ImageNet-22k Full FT (3 seeds, ~88M)
#   4. swin_base           : Swin-Base ImageNet-22k Full FT (3 seeds, ~87M)
#   5. crisisvit_vit_large : CrisisViT-style ViT-Large last-4+pooler (3 seeds, ~52M)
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
    ap = argparse.ArgumentParser(description="DRISHTI-Bn Q2 Phase 2A Modern Baselines")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/DisasterNet")
    ap.add_argument("--repo-dir", default="/content/DRISHTI-Bn")
    ap.add_argument("--data-dir", default="/content/data/processed")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--configs", nargs="+", default=None, help="Optional subset of config_ids")
    return ap.parse_args()


def setup_environment(args):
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
    dict(config_id="clip_zeroshot", label="CLIP ViT-B/16 (Zero-Shot Prompt Ensemble)",
         backbone="openai/clip-vit-base-patch16", norm="clip", lr=0.0, bs=16,
         augment=False, label_smoothing=0.0, zero_shot=True, save_s42=False),
    dict(config_id="clip_lora_r8", label="CLIP ViT-B/16 + LoRA r=8 (PEFT)",
         backbone="openai/clip-vit-base-patch16", norm="clip", lr=1e-4, bs=16,
         augment=False, label_smoothing=0.0, zero_shot=False, save_s42=True),
    dict(config_id="convnext_base", label="ConvNeXt-Base (ImageNet-22k Full FT)",
         backbone="facebook/convnext-base-224-22k", norm="imagenet", lr=5e-5, bs=16,
         augment=False, label_smoothing=0.0, zero_shot=False, save_s42=True),
    dict(config_id="swin_base", label="Swin-Base (ImageNet-22k Full FT)",
         backbone="microsoft/swin-base-patch4-window7-224-in22k", norm="imagenet", lr=5e-5, bs=16,
         augment=False, label_smoothing=0.0, zero_shot=False, save_s42=True),
    dict(config_id="crisisvit_vit_large", label="CrisisViT-style (ViT-Large, last 4 blocks + pooler)",
         backbone="google/vit-large-patch16-224-in21k", norm="vit", lr=2e-5, bs=8,
         augment=True, label_smoothing=0.1, zero_shot=False, save_s42=True),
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

    import cls_only_ablation as C
    import data_loader as DL
    from q2_ablation_models import (
        compute_ece,
        count_parameters,
        measure_latency_ms,
        state_dict_size_mb,
    )
    from q2_modern_models import (
        CLIPVisionLoRAClassifier,
        ConvNeXtClassifier,
        CrisisViTLargeClassifier,
        ImageDataset,
        SwinClassifier,
        build_transforms,
        evaluate_clip_zeroshot,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Switch Colab runtime to GPU (T4 16 GB) before running."

    out_dir = os.path.join(args.drive_root, "results", "q2_upgrade", "phase2")
    logits_dir = os.path.join(out_dir, "logits")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    results_csv = os.path.join(out_dir, "q2_phase2_baselines_summary.csv")
    os.makedirs(logits_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    df = pd.read_csv(csv_path)
    split_csv = os.path.join(args.repo_dir, "results", "defense_fixes", "phase3", "grouped_split.csv")
    sdf = pd.read_csv(split_csv)
    assert (sdf.image_path.values == df.image_path.values).all(), "Dataset order mismatch."
    train_idx, val_idx, test_idx = DL.get_grouped_split_indices(split_csv)
    val_labels_ref = df.iloc[val_idx]["macro_label"].map(C.LABEL_MAP).values.astype(np.int64)
    print(f"[+] Verified grouped split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)} (0 overlap)")

    def build_loaders(norm, augment, bs, seed):
        tr_ds = ImageDataset(csv_path, args.data_dir, build_transforms(norm=norm, augment=augment))
        ev_ds = ImageDataset(csv_path, args.data_dir, build_transforms(norm=norm, augment=False))
        g = torch.Generator()
        g.manual_seed(seed)
        kw = dict(num_workers=2, pin_memory=True)
        tr = DataLoader(Subset(tr_ds, train_idx), batch_size=bs, shuffle=True,
                        worker_init_fn=C.seed_worker, generator=g, **kw)
        va = DataLoader(Subset(ev_ds, val_idx), batch_size=bs, shuffle=False, **kw)
        te = DataLoader(Subset(ev_ds, test_idx), batch_size=bs, shuffle=False, **kw)
        return tr, va, te

    def build_model(cfg):
        cid = cfg["config_id"]
        if cid == "clip_lora_r8":
            return CLIPVisionLoRAClassifier(num_classes=3, model_id=cfg["backbone"], lora_r=8, lora_alpha=16)
        if cid == "convnext_base":
            return ConvNeXtClassifier(num_classes=3, model_id=cfg["backbone"], full_finetune=True)
        if cid == "swin_base":
            return SwinClassifier(num_classes=3, model_id=cfg["backbone"], full_finetune=True)
        if cid == "crisisvit_vit_large":
            return CrisisViTLargeClassifier(num_classes=3, model_id=cfg["backbone"])
        raise ValueError(f"Unknown trainable config_id: {cid}")

    @torch.no_grad()
    def eval_with_logits(model, loader):
        model.eval()
        all_logits, all_labels = [], []
        for batch in loader:
            logits = model(batch["pixel_values"].to(device))
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(batch["labels"].numpy())
        logits_arr = np.concatenate(all_logits, axis=0)
        labels_arr = np.concatenate(all_labels, axis=0)
        return labels_arr, logits_arr.argmax(axis=1), logits_arr

    def completed_keys():
        if not os.path.exists(results_csv):
            return set()
        rdf = pd.read_csv(results_csv)
        done = set()
        for cid, sd in zip(rdf["config_id"], rdf["seed"]):
            if os.path.exists(os.path.join(logits_dir, f"{cid}_s{int(sd)}.npz")):
                done.add((str(cid), int(sd)))
        return done

    def append_row(row):
        new_df = pd.DataFrame([row])
        if os.path.exists(results_csv):
            prev = pd.read_csv(results_csv)
            prev = prev[~((prev["config_id"] == row["config_id"]) & (prev["seed"] == row["seed"]))]
            out_df = pd.concat([prev, new_df], ignore_index=True)
        else:
            out_df = new_df
        out_df.to_csv(results_csv, index=False)

    selected_cfgs = [c for c in CONFIGS if args.configs is None or c["config_id"] in args.configs]

    for cfg in selected_cfgs:
        cid = cfg["config_id"]
        seeds_for_cfg = [42] if cfg["zero_shot"] else args.seeds

        for seed in seeds_for_cfg:
            if (cid, seed) in completed_keys():
                print(f"[SKIP] {cid} seed={seed} already complete.")
                continue

            print(f"\n===== Running {cid} | seed={seed} =====")
            C.set_seed(seed)
            tr_ld, va_ld, te_ld = build_loaders(cfg["norm"], cfg["augment"], cfg["bs"], seed)

            if cfg["zero_shot"]:
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                clip_m, inp_ids, attn_m, vt, vp, val_logits = evaluate_clip_zeroshot(
                    va_ld, device, model_id=cfg["backbone"]
                )
                _, _, _, yt, yp, test_logits = evaluate_clip_zeroshot(
                    te_ld, device, model_id=cfg["backbone"]
                )
                peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                total_minutes = (time.time() - t0) / 60.0
                sample_pv = torch.randn(1, 3, 224, 224, device=device)
                lat_ms = measure_latency_ms(
                    lambda: clip_m(input_ids=inp_ids, attention_mask=attn_m, pixel_values=sample_pv),
                    device, n_warmup=10, n_iters=50,
                )
                _, total_p = count_parameters(clip_m)
                trainable_p = 0
                ckpt_mb = state_dict_size_mb(clip_m.state_dict())
                best_vf1 = f1_score(vt, vp, average="macro", zero_division=0) * 100.0
                best_ep, avg_epoch_sec = 0, 0.0
                del clip_m
            else:
                model = build_model(cfg).to(device)
                trainable_p, total_p = count_parameters(model)
                opt = optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=cfg["lr"], weight_decay=0.01,
                )
                sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
                scaler = torch.amp.GradScaler("cuda")
                crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                epoch_times = []
                best_vf1, best_ep, best_st = -1.0, 0, None

                for ep in range(1, args.epochs + 1):
                    ep_t0 = time.time()
                    model.train()
                    run_loss, n_corr, n_tot = 0.0, 0, 0
                    for batch in tr_ld:
                        pv = batch["pixel_values"].to(device)
                        lbl = batch["labels"].to(device)
                        opt.zero_grad()
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            logits = model(pv)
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

                    vt, vp, _ = eval_with_logits(model, va_ld)
                    vf1 = f1_score(vt, vp, average="macro", zero_division=0) * 100.0
                    print(
                        f"  [{cid} s{seed}] ep {ep:02d}/{args.epochs} | "
                        f"loss={run_loss/n_tot:.4f} | tr_acc={100*n_corr/n_tot:.1f}% | val_F1={vf1:.2f}%"
                    )
                    if vf1 > best_vf1:
                        best_vf1, best_ep = vf1, ep
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                total_minutes = (time.time() - t0) / 60.0
                avg_epoch_sec = float(np.mean(epoch_times))
                ckpt_mb = state_dict_size_mb(best_st)

                model.load_state_dict(best_st)
                model.to(device).eval()
                _, _, val_logits = eval_with_logits(model, va_ld)
                yt, yp, test_logits = eval_with_logits(model, te_ld)

                sample_pv = torch.randn(1, 3, 224, 224, device=device)
                lat_ms = measure_latency_ms(lambda: model(sample_pv), device, n_warmup=10, n_iters=50)

                if cfg["save_s42"] and seed == 42:
                    ckpt_path = os.path.join(ckpt_dir, f"{cid}_s42.pt")
                    torch.save(best_st, ckpt_path)
                    print(f"  [+] Saved checkpoint: {ckpt_path} ({ckpt_mb:.1f} MB)")

                del model, opt, sch, scaler, best_st

            test_probs = F.softmax(torch.from_numpy(test_logits), dim=1).numpy()
            test_ece = compute_ece(test_probs, yt, n_bins=10)
            pf1 = f1_score(yt, yp, average=None, labels=[0, 1, 2], zero_division=0) * 100.0

            np.savez(
                os.path.join(logits_dir, f"{cid}_s{seed}.npz"),
                val_logits=val_logits,
                val_labels=val_labels_ref,
                val_indices=np.array(val_idx, dtype=np.int64),
                test_logits=test_logits,
                test_labels=yt.astype(np.int64),
                test_indices=np.array(test_idx, dtype=np.int64),
            )

            row = dict(
                config_id=cid,
                model_label=cfg["label"],
                backbone=cfg["backbone"],
                norm=cfg["norm"],
                lr=cfg["lr"],
                batch_size=cfg["bs"],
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
                ckpt_mb=round(ckpt_mb, 1),
                peak_vram_gb=round(peak_vram_gb, 3),
                avg_epoch_sec=round(avg_epoch_sec, 1),
                total_minutes=round(total_minutes, 2),
                latency_ms_per_img=round(lat_ms, 2),
                confusion=json.dumps(confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist()),
            )
            append_row(row)
            print(
                f"  ==> {cid} s{seed}: Macro F1={row['macro_f1']:.2f}% "
                f"(SD {pf1[0]:.1f} | HR {pf1[1]:.1f} | AP {pf1[2]:.1f}) | "
                f"ECE={test_ece:.2f}% | VRAM={peak_vram_gb:.2f}GB | {lat_ms:.2f}ms/img"
            )

            del tr_ld, va_ld, te_ld
            gc.collect()
            torch.cuda.empty_cache()

    if not os.path.exists(results_csv):
        return
    res = pd.read_csv(results_csv)
    print("\n" + "=" * 82)
    print("=== Q2 PHASE 2A MODERN BASELINES SUMMARY === (grouped split, test n = %d)" % len(test_idx))
    print("=" * 82)
    for cid in [c["config_id"] for c in CONFIGS]:
        sub = res[res["config_id"] == cid]
        if sub.empty:
            continue
        mf1_m, mf1_s = sub["macro_f1"].mean(), sub["macro_f1"].std(ddof=1) if len(sub) > 1 else 0.0
        ap_m, ap_s = sub["f1_affected"].mean(), sub["f1_affected"].std(ddof=1) if len(sub) > 1 else 0.0
        print(
            f"  {cid:<20} | seeds={len(sub)} | MacroF1={mf1_m:5.2f}±{mf1_s:4.2f}% | "
            f"AP={ap_m:5.2f}±{ap_s:4.2f}% | ECE={sub['test_ece'].mean():4.2f}% | "
            f"Params={int(sub['trainable_params'].iloc[0]):>10,} | "
            f"VRAM={sub['peak_vram_gb'].mean():4.2f}GB | {sub['latency_ms_per_img'].mean():5.2f}ms"
        )
    print("\n--- q2_phase2_baselines_summary.csv ---")
    print(res.to_csv(index=False))
    print(f"Saved results in: {out_dir}")


if __name__ == "__main__":
    main()
