import os
import warnings
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GROUPED_SPLIT = os.path.join(
    ROOT_DIR, "results", "defense_fixes", "phase3", "grouped_split.csv"
)

# Verified via AutoImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
VIT_MEAN, VIT_STD = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_image_transform(norm="vit"):
    """Build deterministic 224x224 evaluation/training transform for the requested norm."""
    if norm == "vit":
        mean, std = VIT_MEAN, VIT_STD
    elif norm == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        raise ValueError(f"Unknown norm '{norm}'. Use 'vit' or 'imagenet'.")
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class DisasterNetMultimodalDataset(Dataset):
    def __init__(self, csv_file, root_dir, max_length=128, norm="vit", transform=None):
        """
        Custom PyTorch Dataset for DRISHTI-Bn / DRISHTI-XAI.
        Loads CrisisMMD-derived Bengali disaster corpus with image, caption, and label.
        """
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir

        # 1. Vision Transformer (ViT) Image Preprocessing (default: ViT-native 0.5/0.5)
        self.transform = transform if transform is not None else build_image_transform(norm=norm)

        # 2. Official BanglaBERT Tokenizer for Text
        self.tokenizer = AutoTokenizer.from_pretrained("csebuetnlp/banglabert")
        self.max_length = max_length

        # 3. Label Encoder Map (Converting text labels to integers)
        self.label_map = {
            'Severe_Damage': 0,
            'Humanitarian_Rescue': 1,
            'Affected_People': 2
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Process Image
        img_path = os.path.join(self.root_dir, row['image_path'])
        image = Image.open(img_path).convert('RGB')
        image_tensor = self.transform(image)

        # Process Bengali Text
        text = str(row['bengali_caption']) if pd.notna(row['bengali_caption']) else ""
        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )

        # Encode Label
        label = torch.tensor(self.label_map[row['macro_label']], dtype=torch.long)

        # Return a dictionary perfectly matching HuggingFace/PyTorch standards
        return {
            'pixel_values': image_tensor,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': label
        }


def get_grouped_split_indices(split_csv=DEFAULT_GROUPED_SPLIT):
    """Load the leakage-free tweet-grouped 80/10/10 train/val/test indices."""
    if not os.path.exists(split_csv):
        raise FileNotFoundError(
            f"Grouped split file not found: {split_csv}. "
            "Expected results/defense_fixes/phase3/grouped_split.csv."
        )
    sdf = pd.read_csv(split_csv)
    train_idx = sdf.loc[sdf["split"] == "train", "index"].astype(int).tolist()
    val_idx = sdf.loc[sdf["split"] == "val", "index"].astype(int).tolist()
    test_idx = sdf.loc[sdf["split"] == "test", "index"].astype(int).tolist()

    assert set(train_idx).isdisjoint(val_idx), "Leakage between train and val indices."
    assert set(train_idx).isdisjoint(test_idx), "Leakage between train and test indices."
    assert set(val_idx).isdisjoint(test_idx), "Leakage between val and test indices."
    return train_idx, val_idx, test_idx


def get_split_indices(csv_path, random_state=42, use_grouped=True, split_csv=DEFAULT_GROUPED_SPLIT):
    """
    Return (train_indices, val_indices, test_indices) as lists of int.

    Defaults to the leakage-free tweet-grouped split (`use_grouped=True`) so no
    tweet_id or identical caption crosses train/val/test. Pass `use_grouped=False`
    only to reproduce legacy pre-audit random splits.
    """
    if use_grouped:
        return get_grouped_split_indices(split_csv=split_csv)

    warnings.warn(
        "Using legacy random stratified split (use_grouped=False), which leaks "
        "multi-image tweets across train/val/test.",
        stacklevel=2,
    )
    df = pd.read_csv(csv_path)
    labels = df['macro_label'].values
    all_indices = list(range(len(df)))

    train_idx, temp_idx = train_test_split(
        all_indices,
        test_size=0.2,
        stratify=labels,
        random_state=random_state
    )
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        stratify=temp_labels,
        random_state=random_state
    )
    return train_idx, val_idx, test_idx


def print_split_stats(df, train_idx, val_idx, test_idx):
    """Print class distribution for each split for verification."""
    print(f"\n{'='*60}")
    print(f"📊 STRATIFIED SPLIT STATISTICS")
    print(f"{'='*60}")
    print(f"Total samples : {len(df)}")
    print(f"Train samples : {len(train_idx)} ({len(train_idx)/len(df)*100:.1f}%)")
    print(f"Val samples   : {len(val_idx)} ({len(val_idx)/len(df)*100:.1f}%)")
    print(f"Test samples  : {len(test_idx)} ({len(test_idx)/len(df)*100:.1f}%)")

    for split_name, indices in [("Train", train_idx), ("Val", val_idx), ("Test", test_idx)]:
        split_labels = df.iloc[indices]['macro_label'].value_counts()
        print(f"\n  {split_name} class distribution:")
        for cls_name in ['Severe_Damage', 'Humanitarian_Rescue', 'Affected_People']:
            count = split_labels.get(cls_name, 0)
            pct = count / len(indices) * 100
            print(f"    {cls_name:<22}: {count:>5} ({pct:.1f}%)")
    print(f"{'='*60}\n")


def get_dataloaders(
    csv_path,
    img_dir,
    batch_size=32,
    split='all',
    random_state=42,
    use_grouped=True,
    split_csv=DEFAULT_GROUPED_SPLIT,
    norm="vit",
    transform=None,
):
    """
    Initialize DataLoaders with the leakage-free grouped 80/10/10 split by default.

    Args:
        csv_path: Path to master_dataset_translated.csv
        img_dir: Path to data/processed/ directory
        batch_size: Batch size for DataLoader
        split: 'all' returns (train, val, test) loaders;
               'train', 'val', 'test' returns only that specific loader
        random_state: Random seed (used only when use_grouped=False)
        use_grouped: Whether to load leakage-free grouped_split.csv (default True)
        split_csv: Path to grouped_split.csv
        norm: 'vit' (0.5/0.5, default) or 'imagenet' (0.485/0.229)
        transform: Optional custom torchvision transform override

    Returns:
        If split='all': (train_loader, val_loader, test_loader)
        Otherwise: single DataLoader for the requested split
    """
    dataset = DisasterNetMultimodalDataset(
        csv_file=csv_path, root_dir=img_dir, norm=norm, transform=transform
    )
    train_idx, val_idx, test_idx = get_split_indices(
        csv_path, random_state=random_state, use_grouped=use_grouped, split_csv=split_csv
    )

    print_split_stats(dataset.df, train_idx, val_idx, test_idx)

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)
    test_dataset = Subset(dataset, test_idx)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    if split == 'all':
        return train_loader, val_loader, test_loader
    elif split == 'train':
        return train_loader
    elif split == 'val':
        return val_loader
    elif split == 'test':
        return test_loader
    else:
        raise ValueError(f"Invalid split '{split}'. Use 'all', 'train', 'val', or 'test'.")
