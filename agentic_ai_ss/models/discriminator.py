"""
AgentTextGAN — Discriminator Module
=====================================
BERT-based binary classifier that distinguishes real from generated text.
Supports:
  • Spectral normalization (Enhancement 3) for training stability
  • Label smoothing to prevent over-confident predictions
  • Gradient penalty (optional WGAN-GP style)

Reference: §3.2 and §5.2 of the technical report.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from transformers import BertModel, BertTokenizer, AutoModel, AutoTokenizer
from typing import Dict, Optional


class BERTDiscriminator(nn.Module):
    """BERT-based discriminator for real vs. generated text classification.

    Architecture:
        BERT encoder → CLS token → MLP classifier → sigmoid

    Enhancements:
        • Spectral normalization on linear layers (prevents mode collapse
          from discriminator over-confidence)
        • Label smoothing (0.1 default)
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        hidden_dim: int = 256,
        dropout: float = 0.3,
        use_spectral_norm: bool = True,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_spectral_norm = use_spectral_norm

        # ── Load BERT encoder ──────────────────────────────────────
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        bert_hidden = self.bert.config.hidden_size  # 768 for base

        # ── Classification head ────────────────────────────────────
        fc1 = nn.Linear(bert_hidden, hidden_dim)
        fc2 = nn.Linear(hidden_dim, 64)
        fc3 = nn.Linear(64, 1)

        if use_spectral_norm:
            fc1 = spectral_norm(fc1)
            fc2 = spectral_norm(fc2)
            fc3 = spectral_norm(fc3)

        self.classifier = nn.Sequential(
            fc1,
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            fc2,
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout / 2),
            fc3,
        )

        # ── Feature extractor (for feature matching loss) ──────────
        self.feature_extractor = nn.Sequential(
            nn.Linear(bert_hidden, hidden_dim),
            nn.LeakyReLU(0.2),
        )

        self.to(self.device)

    # ─────────────────────────────────────────────────────────────────
    # Forward pass
    # ─────────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through BERT encoder + classifier.

        Args:
            input_ids: tokenized input [B, L]
            attention_mask: mask for padding [B, L]
            return_features: if True, also return intermediate features

        Returns:
            dict with:
              'logits': raw logits before sigmoid [B, 1]
              'probs': sigmoid probabilities [B, 1]
              'features': (optional) intermediate features [B, H]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]  # [B, bert_hidden]

        logits = self.classifier(cls_output)  # [B, 1]
        probs = torch.sigmoid(logits)

        result = {"logits": logits, "probs": probs}

        if return_features:
            features = self.feature_extractor(cls_output)
            result["features"] = features

        return result

    # ─────────────────────────────────────────────────────────────────
    # Convenience: classify raw texts
    # ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def classify_texts(
        self,
        texts: list[str],
        max_length: int = 128,
    ) -> list[float]:
        """Classify a list of texts as real (1.0) or fake (0.0).

        Args:
            texts: list of raw text strings
            max_length: max tokenization length

        Returns:
            list of probabilities (real vs fake)
        """
        self.eval()
        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)

        result = self.forward(
            input_ids=encodings["input_ids"],
            attention_mask=encodings["attention_mask"],
        )

        probs = result["probs"].squeeze(-1).cpu().tolist()
        self.train()
        return probs

    # ─────────────────────────────────────────────────────────────────
    # Gradient penalty (WGAN-GP style)
    # ─────────────────────────────────────────────────────────────────
    def compute_gradient_penalty(
        self,
        real_ids: torch.Tensor,
        fake_ids: torch.Tensor,
        real_mask: torch.Tensor,
        fake_mask: torch.Tensor,
        lambda_gp: float = 10.0,
    ) -> torch.Tensor:
        """Compute gradient penalty for WGAN-GP stability.

        Since we operate on discrete tokens, we interpolate in
        embedding space rather than token space.

        Args:
            real_ids: real token ids [B, L]
            fake_ids: fake token ids [B, L]
            real_mask: real attention mask [B, L]
            fake_mask: fake attention mask [B, L]
            lambda_gp: gradient penalty coefficient

        Returns:
            gradient penalty loss scalar
        """
        batch_size = real_ids.size(0)

        # Get embeddings
        with torch.no_grad():
            real_embeds = self.bert.embeddings(real_ids)
            fake_embeds = self.bert.embeddings(fake_ids)

        # Interpolate
        alpha = torch.rand(batch_size, 1, 1, device=self.device)
        min_len = min(real_embeds.size(1), fake_embeds.size(1))
        interpolated = (
            alpha * real_embeds[:, :min_len]
            + (1 - alpha) * fake_embeds[:, :min_len]
        ).requires_grad_(True)

        # Forward through BERT (bypass embedding layer)
        outputs = self.bert(
            inputs_embeds=interpolated,
            attention_mask=real_mask[:, :min_len],
        )
        cls_out = outputs.last_hidden_state[:, 0, :]
        d_out = self.classifier(cls_out)

        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_out,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_out),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.reshape(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)
        penalty = lambda_gp * ((gradient_norm - 1) ** 2).mean()
        return penalty

    # ─────────────────────────────────────────────────────────────────
    # Utility
    # ─────────────────────────────────────────────────────────────────
    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_encoder(self):
        """Freeze BERT encoder, train only classifier head."""
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self):
        """Unfreeze all parameters."""
        for param in self.bert.parameters():
            param.requires_grad = True
