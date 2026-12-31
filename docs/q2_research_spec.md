# DRISHTI-Bn — Q2 Journal Upgrade Research Specification

> **Purpose:** Single source of truth for the Q2 journal upgrade of DRISHTI-Bn (`TASKS.md`).
> **Created:** 2026-12-18 (Phase 0.2)
> **Scope:** Independent Q2 journal submission track (`results/q2_upgrade/`, `thesis_build/q2_journal_paper/`). Existing thesis deliverables under `thesis_build/ieee_paper/` and `thesis_build/DRISHTI-Bn_Thesis_Final.docx` remain preserved as the B.Sc. archive.

---

## 1. Target Venue & Authorship
- **Candidate Q2 Journals:** `PLOS ONE` (primary methodological-rigor fit), `PeerJ Computer Science`, `IEEE Access`, `Natural Hazards`, or `Multimedia Tools and Applications` — **Pending User Confirmation (Task 0.1)**.
- **Authorship:** Jahid Hasan (Student, DIU SWE) and Md. Fahad Hossain (Supervisor, Senior Lecturer, DIU SWE) — co-authorship & author order to be confirmed in Task 0.1.

---

## 2. Locked Q2 Positioning & Framing
- **Working Title Direction:**
  *Parameter-Efficient, Leakage-Free, Explainable, and Calibrated Disaster Image Classification under Low-Resource GPU Budgets: With an Empirical Diagnosis of Machine-Translated Crisis Tweets*
- **Core Claims Supported by Evidence:**
  1. **Leakage Audit & Confounder-Resolved PEFT:** Quantifies how random sample-level splitting inflates performance (`21.3%` test-text overlap) and cleanly isolates LoRA on `ViT-Base/16` (`Image-Only LoRA`) from `BanglaBERT` text fusion under a strict tweet-grouped 3-seed protocol.
  2. **Competitive Accuracy at Low Compute Cost:** Benchmarks against modern vision/vision-language baselines (`CLIP ViT-B/16`, `ConvNeXt-Base`, `Swin-Base`, `CrisisViT-style ViT-Large`) with full compute/efficiency profiling (trainable parameters, checkpoint MB, peak VRAM GB, epoch time, inference latency ms/image) under a single 16 GB T4 GPU budget.
  3. **Minority-Class (`Affected People`) Optimization & Selective Triage:** Evaluates backbone-native normalization, geometric/color augmentation, class-weighted cross-entropy, and focal loss ($\gamma = 2.0$), plus calibrated **Selective Prediction (Risk–Coverage curves)** and Top-2 accuracy for human-in-the-loop disaster triage.
  4. **Cross-Disaster & Unbiased Regional Generalization:** Zero-shot evaluation on **1,911 unseen CrisisMMD disaster images** (`california_wildfires`: 846, `iraq_iran_earthquake`: 328, `mexico_earthquake`: 737; including 222 `Affected People` samples) and an **author-free 3-annotator Bangladeshi external set** ($n = 325$, targeting Fleiss' $\kappa \ge 0.70$).
  5. **Empirical Negative-Result Diagnostic:** Explains *why* machine-translated crisis tweets (`monirbishal/en-bn-nmt`) fail to improve multimodal fusion or generate visual captions, backed by a cleaned-tweet decoder ablation and an open VLM (`BLIP-2` / `Qwen2-VL` + NMT) comparison.

---

## 3. Locked Experimental Protocol
- **Primary Split:** `results/defense_fixes/phase3/grouped_split.csv`
  - `train`: 3,007 | `val`: 373 | `test`: 375 (3,189 disjoint union-find clusters by `tweet_id` or identical caption; 0 cross-split overlap).
- **Random Seeds:** `42`, `123`, `2024` (3 seeds for every trained model and ablation; report mean $\pm$ sample std).
- **Image Preprocessing:**
  - Backbone-native normalization via `AutoImageProcessor`: `mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)` for `google/vit-base-patch16-224-in21k` (fixing the legacy ImageNet `[0.485, 0.456, 0.406]` mismatch), and model-native processors for `CLIP`, `ConvNeXt`, `Swin`, and `ViT-Large`.
  - Explicit Phase 1 ablation comparing ViT-native `(0.5, 0.5, 0.5)` vs legacy ImageNet normalization.
- **Evaluation & Statistical Rigor:**
  - Primary classification metric: unweighted **Macro F1** alongside per-class F1 (`Severe_Damage`, `Humanitarian_Rescue`, `Affected_People`), Macro Precision/Recall, Accuracy, and **ECE** (10 equal-width bins).
  - Statistical significance: **McNemar's test** and **Paired Bootstrap ($B = 2{,}000$ resamples)** $p$-values comparing the best proposed model against baselines.
  - XAI & Triage: **Grad-CAM** (hooked at input of final ViT block, `layers[-2]`), patch-deletion faithfulness across all 375 test images, and **Risk–Coverage selective prediction** curves.
  - Caption diagnostic: `sacreBLEU` (corpus BLEU, chrF), multilingual `BERTScore-F1`, and `distinct-n` on raw vs URL/RT/@/#-cleaned references.
- **Cross-Disaster Unseen Benchmark (Local Raw Annotations Ready):**
  - `california_wildfires_final_data.tsv`: 846 humanitarian images (`SD 602`, `HR 205`, `AP 39`)
  - `iraq_iran_earthquake_final_data.tsv`: 328 humanitarian images (`SD 182`, `HR 44`, `AP 102`)
  - `mexico_earthquake_final_data.tsv`: 737 humanitarian images (`SD 210`, `HR 446`, `AP 81`)
  - **Total:** 1,911 unseen images (including 222 `Affected_People`), `dHash`-verified against the 3,755 training pool.
- **External Bangladeshi Set:** 325 Wikimedia Commons photographs (`bd_external/bd_labels.csv`), recalibrated with independent annotators (removing author self-annotation bias; target Fleiss' $\kappa \ge 0.70$).

---

## 4. Directory & Artifact Layout
- **Results:** `results/q2_upgrade/phase1/`, `phase2/`, `phase3/`, `phase4/` and master fact sheet `results/q2_upgrade/Q2_MASTER_RESULTS.md`
- **Paper Build:** `thesis_build/q2_journal_paper/` (`main.tex`, `refs.bib`, `figs/`, `PRE_SUBMISSION_AUDIT.md`)
- **Archive (Untouched):** `thesis_build/ieee_paper/`, `results/defense_fixes/`

---

## 5. Phase Progress Tracker
| Phase | Scope | Status |
|---|---|---|
| Phase 0 | Workspace, Codebase Cleanup & Q2 Framing Lock | In Progress (`0.2`, `0.3`, `0.4`, `0.5` done; `0.1` journal choice deferred until supervisor review) |
| Phase 1 | Confounder Removal & Leakage-Free Ablation (Grouped, 3 Seeds) | Done (`24/24` runs; confounder resolved; see `results/q2_upgrade/phase1/phase1_report.md`) |
| Phase 2 | Modern Baselines, Minority-Class Optimization & Efficiency Table | Done (`28/28` runs; best: `CLIP ViT-B/16 + LoRA r=8` `82.43±1.49%`, AP `66.71%`; best ECE: `vit_lora_r8_aug_wce` `2.04%`; see `results/q2_upgrade/phase2/phase2_report.md`) |
| Phase 3 | Cross-Disaster Generalization (1,911) & Captioning Diagnostic | Done (`1,705` dHash-dedup unseen images [`199` AP]; `clip_lora_r8` `77.64%` Macro F1, `69.33%` AP, `3.39%` ECE, `p <= 0.032` vs all 6 baselines; cleaned-tweet vs `BLIP+NLLB` diagnostic done; see `results/q2_upgrade/phase3/phase3_report.md`) |
| Phase 4 | Unbiased BD Validation, Selective Triage & Statistical Audit | In Progress (`4.1` done: `docs/bd_external_labelling_guide_v2.md`, `src/q2_bd_calibration_pkg.py`, 18-item zero-leakage calibration quiz + 325-photo blind HTML tool; `4.2` independent BD annotation pending) |
| Phase 5 | Publication-Grade Figures & Q2 Manuscript Writing | Pending |
| Phase 6 | Pre-Submission QA, Code Release & Journal Submission | Pending |
