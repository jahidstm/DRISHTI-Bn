<div align="center">

# DRISHTI-Bn

**An Explainable Multimodal Framework for Bengali Disaster Image Classification with an Evaluation of Caption Generation**

B.Sc. thesis in Software Engineering, Daffodil International University<br>
Jahid Hasan · Supervised by Md. Fahad Hossain

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.x-FFD21F)](https://huggingface.co/)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA-8A2BE2)](https://github.com/huggingface/peft)
[![Gradio](https://img.shields.io/badge/Demo-Gradio-F97316)](app.py)

<img src="docs/images/demo_screenshot.jpg" width="900" alt="The DRISHTI-Bn demo classifying a flooded street in Chattogram as Severe Damage, with a Grad-CAM heat map">

<sub>The demo on a photo of the 2024 floods in Chattogram (photo: Owais Al Qarni, CC BY-SA 4.0, Wikimedia Commons).</sub>

</div>

---

## The problem

Every flood or cyclone produces thousands of photos on social media. Some show collapsed houses, some show rescue boats, and some show people who are stranded and need help. Responders do not have time to look at all of them.

I wanted to know whether a small model could sort these photos into useful groups, explain what it looked at, and work in Bengali, all on the kind of hardware a university lab in Bangladesh actually has: one 16 GB GPU.

DRISHTI-Bn puts each photo into one of three classes:

| Class | Bengali | What it covers |
|-------|---------|----------------|
| Severe Damage | মারাত্মক ক্ষয়ক্ষতি | damaged buildings, roads, trees, vehicles, flooded areas |
| Humanitarian Rescue | উদ্ধার ও ত্রাণ কার্যক্রম | rescue workers, boat rescues, relief distribution |
| Affected People | ক্ষতিগ্রস্ত মানুষ | people who are stranded, injured or displaced |

## What I did

1. **Built a Bengali multimodal dataset.** I took 3,755 humanitarian images from [CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD) and machine-translated their tweets into Bengali.
2. **Removed data leakage.** The first random split had 21.3% of the test texts also present in training, because one tweet often carries several photos and retweets repeat the text. I grouped related samples (3,189 groups) and split by group. This lowered the score from 83.21% to 75.69%, but it made the result honest.
3. **Trained a parameter-efficient model.** ViT-Base/16 for the image and BanglaBERT for the text, both adapted with LoRA. Only 1.38M parameters (about 0.70% of the model) are trained.
4. **Tested whether the model can be trusted.** A deletion test checks whether the Grad-CAM heat maps point at real evidence, and a calibration study checks whether the confidence scores are honest.
5. **Tried it on photos from Bangladesh.** 325 Wikimedia Commons photos of floods and cyclones in Bangladesh, labelled by three annotators.
6. **Evaluated Bengali caption generation.** A decoder trained to write Bengali text about the image. It did not work, and the thesis explains why.

## How the model works

<div align="center">
<img src="figures/figure_3_1_architecture.png" width="850" alt="DRISHTI-Bn architecture">
</div>

The image goes through ViT-Base/16 and the Bengali text through BanglaBERT. Both encoders stay frozen; LoRA (rank 8, α = 16) adds small trainable matrices to the query and value projections of every attention block. The two 768-dimensional `[CLS]` vectors are joined and passed to a small MLP that predicts the class. Grad-CAM, taken at the input of the last ViT block, shows which image regions drove the decision.

The dashed branch is the multi-task variant: a three-layer Transformer decoder that cross-attends to the ViT patch tokens and generates Bengali text.

## Results

All numbers below are on the tweet-grouped test set (n = 375), averaged over three seeds where stated.

<div align="center">
<img src="figures/figure_4_2_baseline_comparison_grouped.png" width="760" alt="Macro F1 of DRISHTI-Bn and two baselines">
</div>

| Model | Seeds | Macro F1 (%) | Trainable params |
|-------|:-----:|:------------:|:----------------:|
| ViT-Only (ViT-Base, last 2 blocks + pooler) | 3 | 73.27 ± 0.39 | 15.16M |
| CrisisViT-style (my re-implementation, ViT-Large) | 1 | 75.87 | 51.96M |
| **DRISHTI-Bn (CLS-Only, LoRA r = 8)** | 3 | **75.69 ± 1.33** | **1.38M** |

**What this shows.** DRISHTI-Bn is about as accurate as a ViT-Large baseline while training 38 times fewer parameters. I do not claim it is better: the gap is well inside the variation between seeds. Accuracy is 88.00 ± 0.27%.

Per-class F1: Severe Damage 93.28, Humanitarian Rescue 88.31, **Affected People 45.48 ± 4.63**. The last class is small (330 images, 32 in the test set) and often looks like the other two, and it is the weakest class in every model I trained.

### Does the Bengali text help?

Not really. I kept the images and changed only the text at test time (seed 42):

| Text given to the model | Macro F1 (%) |
|-------------------------|:------------:|
| Original tweet | 74.83 |
| Generated caption | 76.41 |
| Fixed placeholder "বন্যা পরিস্থিতি" | 76.52 |
| Another sample's tweet | 76.63 |
| Empty text (never seen in training) | 61.95 |

With another sample's tweet, 96.5% of the predictions stay the same. The classifier is effectively image-driven, so I make no claim that combining text and image helps. The demo uses the image with the fixed placeholder.

### Are the explanations faithful?

<div align="center">
<img src="figures/figure_4_9_faithfulness_deletion.png" width="820" alt="Deletion test curves for Grad-CAM, Attention Rollout and random patches">
</div>

I removed the image patches each method ranks as most important and measured the drop in the predicted-class probability, on all 375 test images:

| Method | Top 10% removed | Top 50% removed | Accuracy after 50% |
|--------|:---------------:|:---------------:|:------------------:|
| **Grad-CAM** | **6.92 pp** | **21.27 pp** | **73.87%** |
| Attention Rollout | 0.85 pp | 7.35 pp | 81.60% |
| Random patches | 0.34 pp | 4.16 pp | 86.93% |

Grad-CAM points at evidence the model really uses. The model is also well calibrated without any adjustment: the expected calibration error is 2.57%, and temperature scaling (T* = 1.1349) does not improve it.

<details>
<summary><b>Grad-CAM examples</b> (random test images, not cherry-picked)</summary>
<br>
<div align="center">
<img src="figures/figure_4_4_gradcam_grouped.png" width="420" alt="Grad-CAM examples for three correct predictions and one error">
</div>

The rows are the most confident correct prediction for each class and the most confident error among 21 randomly drawn test images. In the Affected People example the model looks at the floodwater rather than the people, which is a useful reminder that it relies on scene context.
</details>

### Photos from Bangladesh (preliminary)

The training data are mostly from the 2017 hurricanes in the US and the Caribbean, so I collected 325 openly licensed photos of floods and cyclones in Bangladesh from Wikimedia Commons. Three annotators labelled them (Fleiss' κ = 0.613), and a perceptual-hash check found no near-duplicates of CrisisMMD images. The model was only tested on this set, never tuned.

| Metric | Value |
|--------|-------|
| Macro F1 | 81.98% (95% bootstrap CI 76.1–87.2) |
| Accuracy | 89.85% |
| Per-class F1 | SD 93.9 · HR 93.2 · AP 58.8 |
| Macro F1 against each annotator alone | 81.65% · 81.36% · 55.82% |

The score did not drop, but the set is small, the photos are cleaner than typical tweet images, and the result changes a lot depending on who labelled the images. I treat it as a first check, not as proof that the model works in Bangladesh. The images are not redistributed here; [`bd_external/bd_labels.csv`](bd_external/bd_labels.csv) lists the source, author and licence of each one.

### Bengali caption generation (negative result)

The multi-task decoder learned from translated tweets, so it writes tweets: 96.8% of its outputs contain URL fragments and 99.2% contain hashtags. It does not describe the photo.

| Metric (sacreBLEU 2.6.0, beam 3) | Raw references | URLs, mentions and hashtags removed |
|----------------------------------|:--------------:|:-----------------------------------:|
| Corpus BLEU | 14.38 | 0.11 |
| chrF | 14.19 | 8.46 |

On cleaned references, its chrF is below a random training tweet (11.93) and a single constant tweet (15.19). In a blind human evaluation of an earlier checkpoint (100 samples, three raters), generated text scored 1.58 / 1.24 / 1.23 out of 5 for fluency, adequacy and faithfulness, against 3.42 / 3.08 / 3.23 for the reference tweets. Real Bengali captioning will need human-written descriptions of disaster images.

## What I learned

- **Check the split before trusting the score.** My most important correction was not a better model but a better split.
- **Run more than one seed.** My three seeds span about 2.4 points, so smaller differences between single runs mean little.
- **Test whether each input matters.** The text branch looked useful on paper; the ablation showed the model barely uses it.
- **Test the explanation, not just the prediction.** A heat map can look convincing and still be wrong; the deletion test gives a number.

The full list of corrections made during the project is in [`DEFENSE_FIX_PLAN.md`](DEFENSE_FIX_PLAN.md), and [`docs/corrected_claims.md`](docs/corrected_claims.md) records which claims the results support and which they do not.

## Run the demo

```bash
pip install -r requirements.txt
# put cls_only_grouped_s42.pt and drishti_multitask_v3.pt into models/
python app.py        # opens http://127.0.0.1:7860
```

Upload a disaster photo and press the analyse button. The page shows the class in Bengali with an English line underneath, the model's confidence (with a "please check" note below 70%), the share of each class, and a Grad-CAM heat map. The experimental caption decoder sits in a collapsed section and its output is shown unedited. On Windows, `run_demo.bat` starts everything.

On a laptop CPU the models take about two minutes to load, and each photo takes a few seconds.

## Reproduce the results

The GPU experiments run on Google Colab (one T4). Each script is self-contained: paste it into a cell, and it clones this repository, reads the data and checkpoints from `My Drive/DisasterNet/`, and writes the results back to Drive.

| Step | Script |
|------|--------|
| Grouped split, CLS-Only (3 seeds), ViT-Only (3 seeds), CrisisViT-style | [`colab/phase3_grouped_split_seeds.py`](colab/phase3_grouped_split_seeds.py) |
| Multi-task model and caption benchmark | [`colab/phase3b_multitask_retrain.py`](colab/phase3b_multitask_retrain.py) |
| Text ablation | [`colab/phase2_fair_evaluation.py`](colab/phase2_fair_evaluation.py) |
| Grad-CAM, Rollout, deletion test, calibration | [`colab/phase4_xai_calibration.py`](colab/phase4_xai_calibration.py) |

On a CPU:

```bash
python src/caption_metrics_v3.py      # BLEU and chrF with the trivial baselines
python src/human_eval_unblind.py      # human-evaluation scores with the correct A/B mapping
python src/bd_external_eval.py --no-captions   # external test on the Bangladeshi photos
python src/make_phase5_figures.py     # result figures
```

All corrected results and logs are in [`results/defense_fixes/`](results/defense_fixes/).

## Project structure

```
app.py                     Gradio demo
src/
  model.py                 multi-task architecture (ViT + BanglaBERT + LoRA + decoder)
  cls_only_ablation.py     classification-only model (the main model) and its training loop
  train.py, data_loader.py multi-task training loop and dataset
  evaluate.py              predictor with beam search
  caption_metrics_v3.py    sacreBLEU and chrF evaluation
  gradcam_xai.py, attn_rollout_xai.py, temp_scaling_xai.py   explanation and calibration
  human_eval_*.py          human-evaluation preparation and analysis
  bd_*.py                  Bangladesh external test: download, label merging, evaluation
colab/                     self-contained Colab scripts for every GPU experiment
results/defense_fixes/     corrected results, by phase
figures/                   thesis figures
bd_external/               labels and metadata of the Bangladeshi test photos
docs/                      corrected claims, labelling guides
```

## Limitations

- Most training images are hurricane photos from the US and the Caribbean.
- The Bengali texts are machine translations that no one checked by hand.
- The classifier makes little use of the text, so a benefit from combining modalities is not shown.
- Affected People is small and remains the weakest class.
- The caption decoder does not describe images.
- The LoRA-rank and decoder ablations were run once, on the original (leaky) split only.
- The Bangladesh test is small and depends on the annotator.

## Acknowledgements

I thank my supervisor, Md. Fahad Hossain, for his guidance throughout the thesis, and the annotators who helped label the Bangladeshi photos and rate the generated text. The training data come from CrisisMMD (Alam et al., 2018), and the Bangladeshi photos from Wikimedia Commons contributors.

## References

- Alam, F., Ofli, F., & Imran, M. (2018). CrisisMMD: Multimodal Twitter datasets from natural disasters. *ICWSM*.
- Bhattacharjee, A., et al. (2022). BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla. *Findings of NAACL*.
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. *ICLR*.
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9).
- Long, Z., McCreadie, R., & Imran, M. (2023). CrisisViT: A robust vision transformer for crisis image classification. *ISCRAM*.
- Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *BMVC*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.

## Citation

```bibtex
@thesis{hasan2026drishti,
  author = {Jahid Hasan},
  title  = {DRISHTI-Bn: An Explainable Multimodal Framework for Bengali Disaster
            Image Classification with an Evaluation of Caption Generation},
  school = {Daffodil International University},
  year   = {2026},
  type   = {B.Sc. Thesis}
}
```
