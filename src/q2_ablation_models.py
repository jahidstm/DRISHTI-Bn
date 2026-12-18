"""
Modular unimodal and helper utilities for Q2 ablation experiments.

Provides:
- ViTImageClassifier: ViT-Base/16 image-only classifier supporting LoRA rank
  sweeps, frozen head-only, and full fine-tuning.
- BanglaBERTTextClassifier: BanglaBERT text-only classifier with LoRA.
- Parameter counting, state-dict size, ECE calibration, and latency helpers.
"""

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, ViTModel
from peft import LoraConfig, get_peft_model

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model import _find_lora_targets


class ViTImageClassifier(nn.Module):
    """Image-only ViT classifier supporting LoRA, head-only, or full fine-tuning."""

    def __init__(
        self,
        num_classes=3,
        model_id="google/vit-base-patch16-224-in21k",
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
        full_finetune=False,
        train_pooler=False,
    ):
        super().__init__()
        self.vision_encoder = ViTModel.from_pretrained(model_id)
        hidden = self.vision_encoder.config.hidden_size

        if full_finetune:
            for p in self.vision_encoder.parameters():
                p.requires_grad = True
        elif use_lora:
            vit_targets = _find_lora_targets(
                self.vision_encoder, ["q_proj", "v_proj", "query", "value"]
            )
            lora_kwargs = dict(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=vit_targets,
                lora_dropout=0.1,
                bias="none",
            )
            if train_pooler:
                lora_kwargs["modules_to_save"] = ["pooler"]
            self.vision_encoder = get_peft_model(
                self.vision_encoder, LoraConfig(**lora_kwargs)
            )
        else:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, pixel_values):
        pooled = self.vision_encoder(pixel_values=pixel_values).pooler_output
        return self.classifier(pooled)


class BanglaBERTTextClassifier(nn.Module):
    """Text-only BanglaBERT classifier supporting LoRA or frozen encoder."""

    def __init__(
        self,
        num_classes=3,
        model_id="csebuetnlp/banglabert",
        use_lora=True,
        lora_r=8,
        lora_alpha=16,
    ):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(model_id)
        hidden = self.text_encoder.config.hidden_size

        if use_lora:
            bert_targets = _find_lora_targets(
                self.text_encoder, ["query", "value", "q_proj", "v_proj"]
            )
            self.text_encoder = get_peft_model(
                self.text_encoder,
                LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=bert_targets,
                    lora_dropout=0.1,
                    bias="none",
                ),
            )
        else:
            for p in self.text_encoder.parameters():
                p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        cls_vec = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state[:, 0, :]
        return self.classifier(cls_vec)


def count_parameters(model):
    """Return (trainable_params, total_params) integer tuple."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def state_dict_size_mb(state_dict):
    """Estimate serialized state_dict memory footprint in megabytes."""
    total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())
    return total_bytes / (1024 ** 2)


def compute_ece(probs, labels, n_bins=10):
    """Compute Expected Calibration Error (%) across equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (confidences >= lo) & (confidences <= hi) if b == 0 else (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece * 100.0)


@torch.no_grad()
def measure_latency_ms(forward_fn, device, n_warmup=10, n_iters=50):
    """Measure mean single-sample inference latency in milliseconds."""
    is_cuda = torch.device(device).type == "cuda"
    for _ in range(n_warmup):
        forward_fn()
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        forward_fn()
    if is_cuda:
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / n_iters) * 1000.0
