"""
Phase 3.1 — Build Leakage-Free Cross-Disaster Zero-Shot Benchmark (Unseen Events)
=================================================================================
Constructs the unseen cross-disaster test set from the 3 non-hurricane/non-flood
CrisisMMD v2.0 events already stored under data/raw/CrisisMMD_v2.0/:
  - california_wildfires_final_data.tsv
  - iraq_iran_earthquake_final_data.tsv
  - mexico_earthquake_final_data.tsv

Steps:
  1. Map CrisisMMD `image_human` labels to the 3 DRISHTI-Bn macro classes:
       Severe_Damage (0)       <- infrastructure_and_utility_damage, vehicle_damage
       Humanitarian_Rescue (1) <- rescue_volunteering_or_donation_effort
       Affected_People (2)     <- affected_individuals, injured_or_dead_people,
                                  missing_or_found_people
  2. Verify every image opens cleanly via PIL.
  3. Compute 64-bit difference hashes (dHash) for:
       (a) all 3,755 processed Hurricane/Flood images (master_dataset_translated.csv)
       (b) all candidate cross-event images
  4. Remove:
       - exact duplicate image paths within cross-event annotations
       - any cross-event image within Hamming distance <= 6 of the 3,755 training pool
       - within-event near-duplicates (Hamming distance <= 4) so retweeted copies
         of the same photograph do not inflate unseen test counts
  5. Save:
       - results/q2_upgrade/phase3/cross_event_test.csv
       - results/q2_upgrade/phase3/cross_event_prep_summary.json
       - data/cross_event_q2.zip (compact zip of deduplicated unseen images + CSV
         for fast upload to Google Drive / Kaggle in Phase 3.3)

Usage:
  python src/q2_prepare_cross_event.py
"""

import json
import os
import sys
import zipfile
import numpy as np
import pandas as pd
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw", "CrisisMMD_v2.0")
ANN_DIR = os.path.join(RAW_DIR, "annotations")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "results", "q2_upgrade", "phase3")
ZIP_PATH = os.path.join(ROOT, "data", "cross_event_q2.zip")

EVENTS = [
    ("california_wildfires", "california_wildfires_final_data.tsv"),
    ("iraq_iran_earthquake", "iraq_iran_earthquake_final_data.tsv"),
    ("mexico_earthquake", "mexico_earthquake_final_data.tsv"),
]

HUMAN_TO_MACRO = {
    "infrastructure_and_utility_damage": "Severe_Damage",
    "vehicle_damage": "Severe_Damage",
    "rescue_volunteering_or_donation_effort": "Humanitarian_Rescue",
    "affected_individuals": "Affected_People",
    "injured_or_dead_people": "Affected_People",
    "missing_or_found_people": "Affected_People",
}
LABEL_MAP = {"Severe_Damage": 0, "Humanitarian_Rescue": 1, "Affected_People": 2}

CROSS_POOL_HAMMING_THRESH = 6
WITHIN_POOL_HAMMING_THRESH = 4


def compute_dhash_int(img_path, hash_size=8):
    """Return 64-bit integer dHash for an image path."""
    with Image.open(img_path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def min_hamming_distance(h_int, bank_uint64):
    """Vectorized minimum Hamming distance against a numpy uint64 array of hashes."""
    if len(bank_uint64) == 0:
        return 64
    xor = np.bitwise_xor(bank_uint64, np.uint64(h_int))
    # Fast popcount via byte lookup table
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    dists = lut[bytes_view].sum(axis=1)
    return int(dists.min())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Hash all 3,755 processed Hurricane/Flood images (train + val + test pool)
    master_csv = os.path.join(PROC_DIR, "master_dataset_translated.csv")
    master_df = pd.read_csv(master_csv)
    print(f"[+] Computing dHash for {len(master_df)} training-pool images...")
    train_hashes = []
    train_corrupt = 0
    for rel_p in master_df["image_path"]:
        fp = os.path.join(PROC_DIR, rel_p)
        try:
            train_hashes.append(compute_dhash_int(fp))
        except Exception:
            train_corrupt += 1
    train_bank = np.array(train_hashes, dtype=np.uint64)
    print(f"    Hashed {len(train_bank)} training-pool images (unreadable: {train_corrupt})")

    # 2. Load and filter the 3 unseen cross-disaster TSVs
    raw_rows = []
    per_event_raw = {}
    for ev_name, tsv_name in EVENTS:
        df = pd.read_csv(os.path.join(ANN_DIR, tsv_name), sep="\t")
        df = df[df["image_human"].isin(HUMAN_TO_MACRO)].copy()
        df["event"] = ev_name
        df["macro_label"] = df["image_human"].map(HUMAN_TO_MACRO)
        df["label_id"] = df["macro_label"].map(LABEL_MAP)
        per_event_raw[ev_name] = {
            "raw_humanitarian": int(len(df)),
            "by_class": {k: int((df["macro_label"] == k).sum()) for k in LABEL_MAP},
        }
        raw_rows.append(df)

    cand = pd.concat(raw_rows, ignore_index=True)
    n_raw_total = len(cand)
    print(f"\n[+] Raw humanitarian candidates across 3 unseen events: {n_raw_total}")

    # 3. Verify files, compute dHash, and deduplicate
    seen_paths = set()
    kept_records = []
    kept_hashes = []

    dropped_missing = 0
    dropped_dup_path = 0
    dropped_cross_pool = 0
    dropped_within_pool = 0

    for _, row in cand.iterrows():
        rel_img = str(row["image_path"]).replace("\\", "/")
        if rel_img in seen_paths:
            dropped_dup_path += 1
            continue
        seen_paths.add(rel_img)

        full_img = os.path.join(RAW_DIR, rel_img)
        if not os.path.exists(full_img):
            dropped_missing += 1
            continue
        try:
            h_val = compute_dhash_int(full_img)
        except Exception:
            dropped_missing += 1
            continue

        # Cross-pool near-duplicate check against all 3,755 Hurricane/Flood images
        d_train = min_hamming_distance(h_val, train_bank)
        if d_train <= CROSS_POOL_HAMMING_THRESH:
            dropped_cross_pool += 1
            continue

        # Within-pool near-duplicate check (removes retweeted copies of identical scene)
        if kept_hashes:
            d_within = min_hamming_distance(h_val, np.array(kept_hashes, dtype=np.uint64))
            if d_within <= WITHIN_POOL_HAMMING_THRESH:
                dropped_within_pool += 1
                continue

        kept_hashes.append(h_val)
        kept_records.append(
            {
                "event": row["event"],
                "tweet_id": str(row["tweet_id"]),
                "image_id": str(row["image_id"]),
                "image_path": rel_img,
                "image_human": row["image_human"],
                "macro_label": row["macro_label"],
                "label_id": int(row["label_id"]),
                "dhash": f"{h_val:016x}",
                "min_hamming_vs_train": d_train,
                "tweet_text": str(row.get("tweet_text", "")),
            }
        )

    out_df = pd.DataFrame(kept_records)
    csv_out = os.path.join(OUT_DIR, "cross_event_test.csv")
    out_df.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # 4. Summary statistics
    per_event_clean = {}
    for ev_name, _ in EVENTS:
        sub = out_df[out_df["event"] == ev_name]
        per_event_clean[ev_name] = {
            "clean_images": int(len(sub)),
            "by_class": {k: int((sub["macro_label"] == k).sum()) for k in LABEL_MAP},
        }

    summary = {
        "train_pool_hashed": int(len(train_bank)),
        "raw_humanitarian_total": int(n_raw_total),
        "dropped_duplicate_path": int(dropped_dup_path),
        "dropped_missing_or_corrupt": int(dropped_missing),
        "dropped_cross_pool_dhash_le6": int(dropped_cross_pool),
        "dropped_within_pool_dhash_le4": int(dropped_within_pool),
        "final_clean_total": int(len(out_df)),
        "final_by_class": {k: int((out_df["macro_label"] == k).sum()) for k in LABEL_MAP},
        "min_hamming_vs_train_overall": int(out_df["min_hamming_vs_train"].min()),
        "per_event_raw": per_event_raw,
        "per_event_clean": per_event_clean,
    }
    summary_out = os.path.join(OUT_DIR, "cross_event_prep_summary.json")
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 5. Build compact zip of ONLY the clean cross-event images + CSV for fast Drive/Kaggle upload
    print(f"\n[+] Packing compact dataset zip: {ZIP_PATH} ...")
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(csv_out, "cross_event_test.csv")
        for rel_img in out_df["image_path"]:
            zf.write(os.path.join(RAW_DIR, rel_img), rel_img)
    zip_mb = os.path.getsize(ZIP_PATH) / (1024 * 1024)

    print("\n================ PHASE 3.1 CROSS-EVENT SUMMARY ================")
    print(f"Raw humanitarian candidates      : {n_raw_total}")
    print(f"  - Duplicate image_path removed : {dropped_dup_path}")
    print(f"  - Missing / corrupt removed    : {dropped_missing}")
    print(f"  - Near-dup vs train (d<=6)     : {dropped_cross_pool}")
    print(f"  - Within-event near-dup (d<=4) : {dropped_within_pool}")
    print(f"FINAL CLEAN UNSEEN BENCHMARK     : {len(out_df)} images")
    print(f"  Class totals                   : {summary['final_by_class']}")
    print(f"  Min dHash Hamming vs train     : {summary['min_hamming_vs_train_overall']} bits (>6 verified)")
    for ev_name, stats in per_event_clean.items():
        print(f"  - {ev_name:22s}: {stats['clean_images']:4d} imgs | {stats['by_class']}")
    print(f"\n[+] Saved CSV : {csv_out}")
    print(f"[+] Saved JSON: {summary_out}")
    print(f"[+] Saved ZIP : {ZIP_PATH} ({zip_mb:.1f} MB)")


if __name__ == "__main__":
    main()
