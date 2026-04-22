"""
AgentTextGAN — Configuration Module
====================================
Central configuration for all hyperparameters, model settings,
training schedules, and evaluation parameters.

Reference:  §3 and §5 of the AgentTextGAN technical report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# ═══════════════════════════════════════════════════════════════════════
# Data Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DataConfig:
    """Dataset paths, splits, and preprocessing parameters."""

    # ── PubMed ──────────────────────────────────────────────────────
    pubmed_dataset_name: str = "owaiskhan9654/pubmed-multilabel-text-classification"
    pubmed_text_column: str = "abstractText"
    pubmed_max_samples: int = 200_000  # cap for Kaggle dataset

    # ── MIMIC-III (requires IRB) ─────────────────────────────────────
    mimic_path: Optional[str] = None  # path to NOTEEVENTS.csv.gz
    mimic_note_types: List[str] = field(
        default_factory=lambda: ["Discharge summary", "Radiology"]
    )
    mimic_max_samples: int = 100_000

    # ── Common preprocessing ─────────────────────────────────────────
    max_seq_length: int = 128
    min_tokens: int = 20            # filter short texts
    batch_size: int = 16
    num_workers: int = 4
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # ── Tokeniser ────────────────────────────────────────────────────
    tokenizer_name: str = "gpt2"    # shared tokenizer


# ═══════════════════════════════════════════════════════════════════════
# Generator Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class GeneratorConfig:
    """GPT-2 based generator hyperparameters."""

    model_name: str = "gpt2"         # can swap to "distilgpt2" for demo
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_length: int = 128
    temperature: float = 0.9
    top_p: float = 0.92
    top_k: int = 50
    do_sample: bool = True
    num_beams: int = 1
    repetition_penalty: float = 1.2


# ═══════════════════════════════════════════════════════════════════════
# Discriminator Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DiscriminatorConfig:
    """BERT-based discriminator hyperparameters."""

    model_name: str = "bert-base-uncased"  # swap to "distilbert-base-uncased" for demo
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 200
    hidden_dim: int = 256
    dropout: float = 0.3
    use_spectral_norm: bool = True   # Enhancement 3: spectral normalization
    label_smoothing: float = 0.1     # prevent over-confident discriminator


# ═══════════════════════════════════════════════════════════════════════
# LLM Agent Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class AgentConfig:
    """LLM diversity agent settings."""

    # ── Scoring mode ─────────────────────────────────────────────────
    # "local"   → BERTScore-based, no API calls (fast + free)
    # "llm"     → full LLM scoring via API
    # "hybrid"  → local during training, LLM at validation checkpoints
    scoring_mode: str = "local"

    # ── Local scorer ─────────────────────────────────────────────────
    bertscore_model: str = "microsoft/deberta-xlarge-mnli"
    sentence_model: str = "all-MiniLM-L6-v2"  # for sentence embeddings

    # ── LLM API (optional) ──────────────────────────────────────────
    llm_provider: str = "openai"     # "openai" | "anthropic"
    llm_model: str = "gpt-4o-mini"   # or "claude-sonnet-4-20250514"
    llm_max_tokens: int = 200
    llm_temperature: float = 0.7

    # ── Paraphraser ──────────────────────────────────────────────────
    paraphrase_interval: int = 10    # every T steps
    paraphrase_top_p: int = 5        # top-p samples to paraphrase
    paraphrase_temperature: float = 0.8

    # ── Multi-scale diversity (Enhancement 2) ────────────────────────
    use_multiscale: bool = True
    token_weight: float = 0.3        # weight for distinct-n
    sentence_weight: float = 0.4     # weight for BERTScore pairwise
    semantic_weight: float = 0.3     # weight for embedding cluster spread


# ═══════════════════════════════════════════════════════════════════════
# Training Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TrainingConfig:
    """Training loop hyperparameters."""

    # ── Core ─────────────────────────────────────────────────────────
    num_epochs: int = 50
    pretrain_gen_steps: int = 2000   # MLE pre-training for generator
    pretrain_disc_steps: int = 1000  # pre-training for discriminator
    disc_steps_per_gen: int = 1      # D updates per G update
    gen_batch_size: int = 8          # samples generated per step

    # ── Diversity loss (Eq. 3–5 in report) ───────────────────────────
    lambda_max: float = 0.3          # max diversity weight
    beta: float = 0.1                # paraphraser augmentation weight

    # ── Enhancement 1: λ-annealing ──────────────────────────────────
    use_lambda_annealing: bool = True
    lambda_warmup_epochs: int = 5    # ramp up λ over this many epochs

    # ── Enhancement 4: Replay buffer ────────────────────────────────
    use_replay_buffer: bool = True
    replay_buffer_size: int = 1000
    replay_sample_ratio: float = 0.2  # fraction of batch from replay

    # ── Checkpointing ───────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5
    eval_every_n_steps: int = 500
    log_every_n_steps: int = 50

    # ── Gradient ────────────────────────────────────────────────────
    max_grad_norm: float = 1.0
    fp16: bool = False               # mixed precision
    gradient_accumulation_steps: int = 1

    # ── Random seed ─────────────────────────────────────────────────
    seed: int = 42

    def get_lambda(self, epoch: int) -> float:
        """Cosine-annealed λ schedule (Enhancement 1)."""
        if not self.use_lambda_annealing:
            return self.lambda_max
        if epoch >= self.lambda_warmup_epochs:
            return self.lambda_max
        progress = epoch / self.lambda_warmup_epochs
        return self.lambda_max * (1 - math.cos(math.pi * progress)) / 2


# ═══════════════════════════════════════════════════════════════════════
# Evaluation Configuration
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class EvalConfig:
    """Evaluation / metric computation settings."""

    num_eval_samples: int = 500      # samples to generate for eval
    bleu_max_order: int = 4
    self_bleu_sample_size: int = 200
    bertscore_model: str = "microsoft/deberta-xlarge-mnli"
    compute_fid: bool = False        # expensive; disabled by default
    fid_embedding_model: str = "all-MiniLM-L6-v2"


# ═══════════════════════════════════════════════════════════════════════
# Master Config (aggregates all sub-configs)
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    """Top-level configuration aggregating all sub-configs."""

    project_name: str = "AgentTextGAN"
    project_dir: str = "."
    dataset: str = "pubmed"          # "pubmed" | "mimic" | "both"

    data: DataConfig = field(default_factory=DataConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    discriminator: DiscriminatorConfig = field(default_factory=DiscriminatorConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)

    @property
    def output_dir(self) -> Path:
        return Path(self.project_dir) / "outputs"

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.project_dir) / self.training.checkpoint_dir

    def __post_init__(self):
        """Create output directories."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
# Quick presets
# ═══════════════════════════════════════════════════════════════════════

def get_demo_config() -> Config:
    """Lightweight config for Streamlit demo / HF Spaces."""
    cfg = Config()
    cfg.generator.model_name = "distilgpt2"
    cfg.discriminator.model_name = "distilbert-base-uncased"
    cfg.data.max_seq_length = 64
    cfg.data.batch_size = 8
    cfg.training.num_epochs = 5
    cfg.training.pretrain_gen_steps = 200
    cfg.training.pretrain_disc_steps = 100
    cfg.agent.scoring_mode = "local"
    cfg.evaluation.num_eval_samples = 100
    return cfg


def get_full_config() -> Config:
    """Full research config for GPU training."""
    return Config()
