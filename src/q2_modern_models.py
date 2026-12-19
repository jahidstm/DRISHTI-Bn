"""
Modern vision/VLM baselines, augmentation transforms, and imbalance-aware losses
for DRISHTI-Bn Q2 Phase 2 experiments.

Models:
- CLIPVisionLoRAClassifier (openai/clip-vit-base-patch16 + LoRA)
- ConvNeXtClassifier       (facebook/convnext-base-224-22k)
- SwinClassifier           (microsoft/swin-base-patch4-window7-224-in22k)
- CrisisViTLargeClassifier (google/vit-large-patch16-224-in21k, last 4 blocks + pooler)
- CLIP zero-shot prompt ensemble (CLIP_PROMPTS)

Losses & Transforms:
- build_transforms(norm, augment)
- compute_sqrt_class_weights(labels)
- FocalLoss(alpha, gamma=2.0)
- ImageDataset
"""

import os
import re
import sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import (
    CLIPModel,
    CLIPProcessor,
    CLIPVisionModel,
    ConvNextModel,
    SwinModel,
    ViTModel,
)
from peft import LoraConfig, get_peft_model

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model import _find_lora_targets

LABEL_NAMES = ["Severe_Damage", "Humanitarian_Rescue", "Affected_People"]
LABEL_MAP = {n: i for i, n in enumerate(LABEL_NAMES)}

NORM_PRESETS = {
    "vit": ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    "clip": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}

CLIP_PROMPTS = [
    # Class 0: Severe_Damage
    [
        "a photo of severe building, road, or vehicle damage after a flood or storm",
        "destroyed infrastructure, fallen trees, and flooded streets after a natural disaster",
        "collapsed houses, damaged cars, and severe disaster destruction",
    ],
    # Class 1: Humanitarian_Rescue
    [
        "a photo of rescue workers, boats, or volunteers helping people during a flood",
        "humanitarian relief distribution, donated aid supplies, or emergency rescue effort",
        "rescuers and emergency responders evacuating disaster victims",
    ],
    # Class 2: Affected_People
    [
        "a photo of stranded, displaced, or injured disaster victims needing help",
        "flood-affected civilians and families wading through floodwater",
        "affected people suffering from a hurricane or flood disaster",
    ],
]


def build_transforms(norm="vit", augment=False):
    """Build backbone-native 224x224 train/eval image transform."""
    if norm not in NORM_PRESETS:
        raise ValueError(f"Unknown norm '{norm}'. Choose from {list(NORM_PRESETS)}.")
    mean, std = NORM_PRESETS[norm]
    if augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class ImageDataset(Dataset):
    """Fast image-only dataset reading master_dataset_translated.csv."""

    def __init__(self, csv_file, root_dir, transform):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.labels = self.df["macro_label"].map(LABEL_MAP).values.astype(np.int64)
        self.paths = self.df["image_path"].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.paths[idx])
        img = Image.open(img_path).convert("RGB")
        return {
            "pixel_values": self.transform(img),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def compute_sqrt_class_weights(labels, num_classes=3):
    """Inverse-sqrt dampened class weights normalized to mean=1.0."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero-count class in labels: {counts}")
    inv = len(labels) / (num_classes * counts)
    w = np.sqrt(inv)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha weights."""

    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = float(gamma)
        if alpha is not None:
            self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        else:
            self.alpha = None

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal_term = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * focal_term * ce
        else:
            loss = focal_term * ce
        return loss.mean()


def _mlp_head(in_dim, num_classes=3):
    return nn.Sequential(
        nn.Linear(in_dim, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes),
    )


class CLIPVisionLoRAClassifier(nn.Module):
    """CLIP ViT-B/16 vision encoder adapted with LoRA + MLP classification head."""

    def __init__(
        self,
        num_classes=3,
        model_id="openai/clip-vit-base-patch16",
        lora_r=8,
        lora_alpha=16,
        use_lora=True,
    ):
        super().__init__()
        self.vision_encoder = CLIPVisionModel.from_pretrained(model_id)
        hidden = self.vision_encoder.config.hidden_size

        if use_lora:
            targets = _find_lora_targets(
                self.vision_encoder, ["q_proj", "v_proj", "query", "value"]
            )
            self.vision_encoder = get_peft_model(
                self.vision_encoder,
                LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=targets,
                    lora_dropout=0.1,
                    bias="none",
                ),
            )
        else:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        self.classifier = _mlp_head(hidden, num_classes)

    def forward(self, pixel_values):
        pooled = self.vision_encoder(pixel_values=pixel_values).pooler_output
        return self.classifier(pooled)


class ConvNeXtClassifier(nn.Module):
    """Modern pure-CNN baseline using ConvNeXt-Base (ImageNet-22k)."""

    def __init__(
        self,
        num_classes=3,
        model_id="facebook/convnext-base-224-22k",
        full_finetune=True,
    ):
        super().__init__()
        self.backbone = ConvNextModel.from_pretrained(model_id)
        hidden = self.backbone.config.hidden_sizes[-1]
        if not full_finetune:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.classifier = _mlp_head(hidden, num_classes)

    def forward(self, pixel_values):
        pooled = self.backbone(pixel_values=pixel_values).pooler_output
        return self.classifier(pooled)


class SwinClassifier(nn.Module):
    """Hierarchical Vision Transformer baseline using Swin-Base (ImageNet-22k)."""

    def __init__(
        self,
        num_classes=3,
        model_id="microsoft/swin-base-patch4-window7-224-in22k",
        full_finetune=True,
    ):
        super().__init__()
        self.backbone = SwinModel.from_pretrained(model_id)
        hidden = self.backbone.config.hidden_size
        if not full_finetune:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.classifier = _mlp_head(hidden, num_classes)

    def forward(self, pixel_values):
        pooled = self.backbone(pixel_values=pixel_values).pooler_output
        return self.classifier(pooled)


LAST4_VIT_LARGE = re.compile(r"(encoder\.layer|layers)\.(20|21|22|23)\.")


class CrisisViTLargeClassifier(nn.Module):
    """CrisisViT-style ViT-Large baseline (last 4 blocks + pooler unfrozen)."""

    def __init__(
        self,
        num_classes=3,
        model_id="google/vit-large-patch16-224-in21k",
    ):
        super().__init__()
        self.vision_encoder = ViTModel.from_pretrained(model_id)
        hidden = self.vision_encoder.config.hidden_size
        for n, p in self.vision_encoder.named_parameters():
            p.requires_grad = bool(LAST4_VIT_LARGE.search(n)) or "pooler" in n
        self.classifier = _mlp_head(hidden, num_classes)

    def forward(self, pixel_values):
        pooled = self.vision_encoder(pixel_values=pixel_values).pooler_output
        return self.classifier(pooled)


@torch.no_grad()
def evaluate_clip_zeroshot(loader, device, model_id="openai/clip-vit-base-patch16"):
    """Zero-shot CLIP evaluation via prompt-ensemble logits_per_image (transformers 4/5 safe)."""
    clip_model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)

    flat_prompts = [p for cls_prompts in CLIP_PROMPTS for p in cls_prompts]
    n_classes = len(CLIP_PROMPTS)
    n_per_class = len(CLIP_PROMPTS[0])
    txt = processor(text=flat_prompts, return_tensors="pt", padding=True, truncation=True)
    input_ids = txt["input_ids"].to(device)
    attention_mask = txt["attention_mask"].to(device)

    all_logits, all_labels = [], []
    for batch in loader:
        pv = batch["pixel_values"].to(device)
        out = clip_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pv,
        )
        # [B, n_classes * n_per_class] -> [B, n_classes]
        class_logits = out.logits_per_image.view(pv.size(0), n_classes, n_per_class).mean(dim=-1)
        all_logits.append(class_logits.detach().float().cpu().numpy())
        all_labels.append(batch["labels"].numpy())

    logits_arr = np.concatenate(all_logits, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    preds_arr = logits_arr.argmax(axis=1)
    return clip_model, input_ids, attention_mask, labels_arr, preds_arr, logits_arr
