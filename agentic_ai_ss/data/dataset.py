"""
AgentTextGAN — Dataset Module
===============================
Data loading and preprocessing for PubMed Abstracts.

Source: Kaggle (bonhart/pubmed-abstracts)
  - ~13,200 rows × 8 topic columns
  - Each cell contains (list_of_abstracts, title_string)
  - Topics: deep_learning, covid_19, human_connectome, virtual_reality,
            brain_machine_interfaces, electroactive_polymers,
            pedot_electrodes, neuroprosthetics

Preprocessing pipeline:
  • Extract abstracts fro m all topic columns
  • Clean citation markers, URLs, normalize whitespace
  • Length filtering (min 20 tokens)
  • Train / val / test split (80/10/10)

Reference: §4 of the technical report.
"""

from __future__ import annotations

import ast
import re
import os
from typing import List, Optional, Tuple, Dict

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer
from loguru import logger

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import kagglehub
except ImportError:
    kagglehub = None


# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

KAGGLE_DATASET = "bonhart/pubmed-abstracts"
DATASET_CSV = "pubmed_abstracts.csv"

# Topic columns that contain (abstracts_list, title) tuples
TOPIC_COLUMNS = [
    "deep_learning",
    "covid_19",
    "human_connectome",
    "virtual_reality",
    "brain_machine_interfaces",
    "electroactive_polymers",
    "pedot_electrodes",
    "neuroprosthetics",
]


# ═══════════════════════════════════════════════════════════════════════
# Text Preprocessing
# ═══════════════════════════════════════════════════════════════════════

def preprocess_text(text: str, min_tokens: int = 20) -> Optional[str]:
    """Clean and preprocess a biomedical abstract.

    Steps:
        1. Remove citation markers [1], [2,3] etc.
        2. Remove URLs
        3. Normalize whitespace
        4. Filter by minimum token count

    Args:
        text: raw text string
        min_tokens: minimum number of tokens to keep

    Returns:
        cleaned text or None if too short
    """
    if not text or not isinstance(text, str):
        return None

    # Remove citation markers
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)

    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+\.\S+", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Check minimum length
    tokens = text.split()
    if len(tokens) < min_tokens:
        return None

    return text


def parse_cell(cell_value) -> Tuple[List[str], str]:
    """Parse a dataset cell containing (abstracts_list, title_string).

    The cells are stored as string representations of Python tuples:
        "(['abstract1', 'abstract2'], 'Title text')"

    Args:
        cell_value: raw cell string from the CSV

    Returns:
        tuple of (list_of_abstracts, title_string)
    """
    if pd is not None and pd.isna(cell_value):
        return [], ""

    if not isinstance(cell_value, str):
        return [], ""

    try:
        parsed = ast.literal_eval(cell_value)
        if isinstance(parsed, tuple) and len(parsed) == 2:
            abstracts, title = parsed
            if isinstance(abstracts, list):
                return abstracts, str(title)
        return [], ""
    except (ValueError, SyntaxError):
        # Might be a plain string
        return [], str(cell_value)


# ═══════════════════════════════════════════════════════════════════════
# PubMed Dataset
# ═══════════════════════════════════════════════════════════════════════

class PubMedDataset(Dataset):
    """PubMed biomedical abstracts dataset from Kaggle.

    Downloads and processes the bonhart/pubmed-abstracts dataset,
    extracting abstracts and titles from all 8 topic columns.
    """

    def __init__(
        self,
        tokenizer_name: str = "gpt2",
        max_length: int = 128,
        min_tokens: int = 20,
        max_samples: Optional[int] = None,
    ):
        self.max_length = max_length
        self.min_tokens = min_tokens

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load and preprocess data
        self.texts = self._load_data(max_samples)
        logger.info(f"PubMed dataset loaded: {len(self.texts)} abstracts")

    def _load_data(self, max_samples: Optional[int] = None) -> List[str]:
        """Download and extract PubMed abstracts from Kaggle dataset.

        Returns:
            list of cleaned abstract strings
        """
        if pd is None:
            raise ImportError("pandas is required: pip install pandas")

        # ── Step 1: Get dataset path ──────────────────────────────
        csv_path = self._get_dataset_path()
        logger.info(f"Loading PubMed CSV from: {csv_path}")

        # ── Step 2: Read CSV ──────────────────────────────────────
        df = pd.read_csv(csv_path)
        logger.info(f"CSV loaded: {len(df)} rows, columns: {list(df.columns)}")

        # ── Step 3: Extract abstracts from all topic columns ──────
        all_texts = []

        for col in TOPIC_COLUMNS:
            if col not in df.columns:
                logger.warning(f"Column '{col}' not found in dataset, skipping")
                continue

            col_count = 0
            for _, cell in df[col].items():
                abstracts, title = parse_cell(cell)

                # Add abstracts
                for abstract in abstracts:
                    cleaned = preprocess_text(abstract, self.min_tokens)
                    if cleaned:
                        all_texts.append(cleaned)
                        col_count += 1

                # Add title if it's long enough
                cleaned_title = preprocess_text(title, self.min_tokens)
                if cleaned_title:
                    all_texts.append(cleaned_title)
                    col_count += 1

                if max_samples and len(all_texts) >= max_samples:
                    break

            logger.info(f"  Column '{col}': extracted {col_count} texts")

            if max_samples and len(all_texts) >= max_samples:
                break

        # ── Step 4: Deduplicate ───────────────────────────────────
        unique_texts = list(set(all_texts))
        logger.info(
            f"Total extracted: {len(all_texts)}, "
            f"after dedup: {len(unique_texts)}"
        )

        if max_samples:
            unique_texts = unique_texts[:max_samples]

        return unique_texts

    @staticmethod
    def _get_dataset_path() -> str:
        """Download dataset via kagglehub or locate cached version.

        Returns:
            path to the pubmed_abstracts.csv file
        """
        # Try kagglehub download
        if kagglehub is not None:
            try:
                dataset_dir = kagglehub.dataset_download(KAGGLE_DATASET)
                csv_path = os.path.join(dataset_dir, DATASET_CSV)
                if os.path.exists(csv_path):
                    return csv_path
            except Exception as e:
                logger.warning(f"kagglehub download failed: {e}")

        # Check common cache locations
        cache_paths = [
            os.path.expanduser(
                f"~/.cache/kagglehub/datasets/{KAGGLE_DATASET.replace('/', '/')}/versions/1/{DATASET_CSV}"
            ),
            os.path.join("data", DATASET_CSV),
            DATASET_CSV,
        ]

        for path in cache_paths:
            if os.path.exists(path):
                return path

        raise FileNotFoundError(
            f"PubMed dataset not found. Install kagglehub and run:\n"
            f"  import kagglehub\n"
            f"  kagglehub.dataset_download('{KAGGLE_DATASET}')\n"
            f"Or manually place '{DATASET_CSV}' in the data/ directory."
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "text": text,
        }


# ═══════════════════════════════════════════════════════════════════════
# DataLoader Factory
# ═══════════════════════════════════════════════════════════════════════

def get_dataloader(
    tokenizer_name: str = "gpt2",
    max_length: int = 128,
    batch_size: int = 16,
    max_samples: Optional[int] = None,
    num_workers: int = 0,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test data loaders from PubMed abstracts.

    Args:
        tokenizer_name: tokenizer to use
        max_length: max sequence length
        batch_size: batch size
        max_samples: limit number of samples
        num_workers: dataloader workers
        train_ratio: training set fraction
        val_ratio: validation set fraction

    Returns:
        tuple of (train_loader, val_loader, test_loader)
    """
    dataset = PubMedDataset(
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        max_samples=max_samples,
    )

    # Split dataset
    total = len(dataset)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    test_size = total - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    def collate_fn(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        texts = [b["text"] for b in batch]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "texts": texts,
        }

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
    )

    logger.info(
        f"DataLoaders created: train={train_size}, val={val_size}, test={test_size}"
    )
    return train_loader, val_loader, test_loader
