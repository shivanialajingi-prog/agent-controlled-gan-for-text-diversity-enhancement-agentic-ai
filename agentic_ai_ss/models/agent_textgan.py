"""
AgentTextGAN — Full System Module
===================================
Orchestrates the Generator, Discriminator, and LLM Agent
into a unified AgentTextGAN system.

This module ties together:
  • Text generation (G_θ → fake samples)
  • Discrimination (D_φ → real/fake classification)
  • Diversity scoring (Agent A → S_div)
  • Paraphrasing (Agent A → pseudo-diverse samples)
  • Reward computation (R → L_total)

Reference: §3 (System Overview) of the technical report.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any

from models.generator import AgentTextGenerator
from models.discriminator import BERTDiscriminator
from agents.diversity_agent import (
    LocalDiversityScorer,
    LLMDiversityAgent,
    HybridDiversityAgent,
)
from training.losses import (
    adversarial_loss_d,
    adversarial_loss_g,
    diversity_augmented_loss,
    compute_total_loss,
    feature_matching_loss,
)
from config.config import Config


class AgentTextGAN(nn.Module):
    """Complete AgentTextGAN system.

    Components:
        1. Generator G_θ   — GPT-2 fine-tuned
        2. Discriminator D_φ — BERT-based classifier
        3. LLM Agent A      — Diversity scorer + paraphraser
        4. Reward Module R   — Aggregates all loss signals
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ── 1. Generator ──────────────────────────────────────────
        self.generator = AgentTextGenerator(
            model_name=config.generator.model_name,
            max_length=config.data.max_seq_length,
            temperature=config.generator.temperature,
            top_p=config.generator.top_p,
            top_k=config.generator.top_k,
            device=self.device,
        )

        # ── 2. Discriminator ─────────────────────────────────────
        self.discriminator = BERTDiscriminator(
            model_name=config.discriminator.model_name,
            hidden_dim=config.discriminator.hidden_dim,
            dropout=config.discriminator.dropout,
            use_spectral_norm=config.discriminator.use_spectral_norm,
            device=self.device,
        )

        # ── 3. Diversity Agent ────────────────────────────────────
        self._init_agent(config.agent)

        # ── Training state ────────────────────────────────────────
        self.global_step = 0
        self.epoch = 0

    def _init_agent(self, agent_config):
        """Initialize the appropriate diversity agent."""
        local_scorer = LocalDiversityScorer(
            sentence_model_name=agent_config.sentence_model,
            use_multiscale=agent_config.use_multiscale,
            token_weight=agent_config.token_weight,
            sentence_weight=agent_config.sentence_weight,
            semantic_weight=agent_config.semantic_weight,
            device=self.device,
        )

        llm_agent = None
        if agent_config.scoring_mode in ("llm", "hybrid"):
            llm_agent = LLMDiversityAgent(
                provider=agent_config.llm_provider,
                model=agent_config.llm_model,
                max_tokens=agent_config.llm_max_tokens,
                temperature=agent_config.paraphrase_temperature,
            )

        self.agent = HybridDiversityAgent(
            local_scorer=local_scorer,
            llm_agent=llm_agent,
            scoring_mode=agent_config.scoring_mode,
        )

    # ─────────────────────────────────────────────────────────────────
    # Generation
    # ─────────────────────────────────────────────────────────────────
    def generate(
        self,
        batch_size: int = 8,
        prompt: str = "",
        max_length: Optional[int] = None,
    ) -> List[str]:
        """Generate a batch of text samples.

        Args:
            batch_size: number of samples
            prompt: optional conditioning prompt
            max_length: max sequence length

        Returns:
            list of generated text strings
        """
        return self.generator.generate_batch(
            batch_size=batch_size,
            prompt=prompt,
            max_length=max_length,
        )

    # ─────────────────────────────────────────────────────────────────
    # Discriminate
    # ─────────────────────────────────────────────────────────────────
    def discriminate(
        self,
        texts: List[str],
        max_length: int = 128,
    ) -> Dict[str, Any]:
        """Classify texts through the discriminator.

        Args:
            texts: raw text strings
            max_length: tokenization length

        Returns:
            dict with 'probs', 'logits', optional 'features'
        """
        encodings = self.discriminator.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

        return self.discriminator(
            input_ids=encodings["input_ids"],
            attention_mask=encodings["attention_mask"],
            return_features=True,
        )

    # ─────────────────────────────────────────────────────────────────
    # Score diversity
    # ─────────────────────────────────────────────────────────────────
    def score_diversity(
        self,
        texts: List[str],
        use_llm: bool = False,
    ) -> float:
        """Score the diversity of generated texts.

        Args:
            texts: generated text samples
            use_llm: force LLM scoring

        Returns:
            diversity score in [0, 1]
        """
        return self.agent.score_diversity(texts, use_llm=use_llm)

    def get_detailed_diversity(self, texts: List[str]) -> dict:
        """Get detailed diversity breakdown."""
        return self.agent.get_detailed_scores(texts)

    # ─────────────────────────────────────────────────────────────────
    # Paraphrase
    # ─────────────────────────────────────────────────────────────────
    def paraphrase_batch(self, texts: List[str]) -> List[str]:
        """Paraphrase a batch of texts for augmentation.

        Args:
            texts: generated texts to paraphrase

        Returns:
            list of paraphrased texts
        """
        return self.agent.paraphrase_batch(texts)

    # ─────────────────────────────────────────────────────────────────
    # Compute losses (Reward Module R)
    # ─────────────────────────────────────────────────────────────────
    def compute_discriminator_loss(
        self,
        real_texts: List[str],
        fake_texts: List[str],
        max_length: int = 128,
    ) -> Dict[str, torch.Tensor]:
        """Compute discriminator loss on real and fake batches.

        Args:
            real_texts: real text samples
            fake_texts: generated text samples
            max_length: tokenization length

        Returns:
            dict with 'loss', 'real_acc', 'fake_acc'
        """
        real_result = self.discriminate(real_texts, max_length)
        fake_result = self.discriminate(fake_texts, max_length)

        loss = adversarial_loss_d(
            real_result["logits"],
            fake_result["logits"],
            label_smoothing=self.config.discriminator.label_smoothing,
        )

        real_acc = (real_result["probs"] > 0.5).float().mean()
        fake_acc = (fake_result["probs"] < 0.5).float().mean()

        return {
            "loss": loss,
            "real_acc": real_acc.item(),
            "fake_acc": fake_acc.item(),
            "overall_acc": ((real_acc + fake_acc) / 2.0).item(),
        }

    def compute_generator_loss(
        self,
        fake_texts: List[str],
        real_texts: Optional[List[str]] = None,
        lambda_div: float = 0.3,
        beta: float = 0.1,
        use_paraphraser: bool = False,
        max_length: int = 128,
    ) -> Dict[str, Any]:
        """Compute the full generator loss (Eq. 5).

        L_total = L_GAN - λ·S_div(B) + β·L_aug

        Args:
            fake_texts: generated text samples
            real_texts: real text samples (for feature matching)
            lambda_div: diversity weight
            beta: paraphraser augmentation weight
            use_paraphraser: whether to include paraphraser loss
            max_length: tokenization length

        Returns:
            dict with all loss components
        """
        # Adversarial loss
        fake_result = self.discriminate(fake_texts, max_length)
        gen_adv_loss = adversarial_loss_g(fake_result["logits"])

        # Diversity score
        diversity_score = self.score_diversity(fake_texts)

        # Feature matching (optional)
        fm_loss = None
        if real_texts is not None:
            real_result = self.discriminate(real_texts, max_length)
            fm_loss = feature_matching_loss(
                real_result["features"],
                fake_result["features"],
            )

        # Paraphraser augmentation (optional)
        para_logits = None
        paraphrased_texts = None
        if use_paraphraser:
            paraphrased_texts = self.paraphrase_batch(fake_texts)
            para_result = self.discriminate(paraphrased_texts, max_length)
            para_logits = para_result["logits"]

        # Total loss
        total_loss = compute_total_loss(
            gen_adv_loss=gen_adv_loss,
            diversity_score=diversity_score,
            lambda_div=lambda_div,
            para_logits=para_logits,
            beta=beta,
            feature_match_loss=fm_loss,
        )

        return {
            "total_loss": total_loss,
            "adv_loss": gen_adv_loss.item(),
            "diversity_score": diversity_score,
            "feature_match_loss": fm_loss.item() if fm_loss is not None else 0.0,
            "paraphrased_texts": paraphrased_texts,
            "fake_probs": fake_result["probs"].mean().item(),
        }

    # ─────────────────────────────────────────────────────────────────
    # System info
    # ─────────────────────────────────────────────────────────────────
    def get_system_info(self) -> Dict[str, Any]:
        """Return system configuration and parameter counts."""
        return {
            "generator_params": self.generator.get_num_params(),
            "discriminator_params": self.discriminator.get_num_params(),
            "generator_model": self.config.generator.model_name,
            "discriminator_model": self.config.discriminator.model_name,
            "scoring_mode": self.config.agent.scoring_mode,
            "device": str(self.device),
            "lambda_max": self.config.training.lambda_max,
            "beta": self.config.training.beta,
        }
