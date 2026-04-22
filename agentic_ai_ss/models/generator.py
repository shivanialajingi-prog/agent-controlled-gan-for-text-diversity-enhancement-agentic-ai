"""
AgentTextGAN — Generator Module
================================
Transformer-based text generator built on GPT-2 (fine-tuned).
Supports:
  • MLE pre-training on biomedical corpora
  • Temperature / top-p / top-k sampling
  • Batch generation for adversarial training
  • Gumbel-Softmax relaxation (optional, for gradient flow)

Reference: §3.1 and §5.1 of the technical report.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer, GPT2Config
from typing import List, Optional, Dict, Any


class AgentTextGenerator(nn.Module):
    """GPT-2 based text generator for AgentTextGAN.

    The generator transforms noise z ~ N(0, I) (prepended as a learned
    embedding) along with an optional prompt into biomedical text.
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        max_length: int = 128,
        temperature: float = 0.9,
        top_p: float = 0.92,
        top_k: int = 50,
        noise_dim: int = 64,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.noise_dim = noise_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ── Load pre-trained GPT-2 ─────────────────────────────────
        self.tokenizer = GPT2Tokenizer.from_pretrained(
            model_name,
            padding_side="left",
        )
        self.model = GPT2LMHeadModel.from_pretrained(model_name)

        # Set pad token (GPT-2 doesn't have one by default)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # ── Noise projection ────────────────────────────────────────
        # Maps noise vector z to a sequence of embeddings prepended to input
        hidden_size = self.model.config.n_embd
        self.noise_proj = nn.Sequential(
            nn.Linear(noise_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )

        self.to(self.device)

    # ─────────────────────────────────────────────────────────────────
    # Forward pass (MLE training)
    # ─────────────────────────────────────────────────────────────────
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for MLE pre-training and adversarial training.

        Args:
            input_ids: tokenized input tensor [B, L]
            attention_mask: attention mask [B, L]
            labels: target token ids for loss computation [B, L]
            noise: optional noise vector z [B, noise_dim]

        Returns:
            dict with 'logits', 'loss' (if labels provided), 'hidden_states'
        """
        batch_size = input_ids.size(0)

        if noise is not None:
            # Project noise to embedding space and prepend
            noise_emb = self.noise_proj(noise).unsqueeze(1)  # [B, 1, H]
            inputs_embeds = self.model.transformer.wte(input_ids)  # [B, L, H]
            inputs_embeds = torch.cat([noise_emb, inputs_embeds], dim=1)  # [B, L+1, H]

            # Extend attention mask
            if attention_mask is not None:
                noise_mask = torch.ones(batch_size, 1, device=self.device)
                attention_mask = torch.cat([noise_mask, attention_mask], dim=1)

            # Extend labels (ignore noise position)
            if labels is not None:
                ignore_label = torch.full(
                    (batch_size, 1), -100, dtype=torch.long, device=self.device
                )
                labels = torch.cat([ignore_label, labels], dim=1)

            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
            )
        else:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels if labels is not None else input_ids,
            )

        result = {"logits": outputs.logits}
        if outputs.loss is not None:
            result["loss"] = outputs.loss
        return result

    # ─────────────────────────────────────────────────────────────────
    # Text generation
    # ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def generate_sample(
        self,
        prompt: str = "",
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """Generate text samples given an optional prompt.

        Args:
            prompt: text prompt to condition generation
            max_length: maximum sequence length
            temperature: sampling temperature
            top_p: nucleus sampling threshold
            top_k: top-k sampling
            num_return_sequences: number of outputs

        Returns:
            list of generated text strings
        """
        self.eval()
        max_length = max_length or self.max_length
        temperature = temperature or self.temperature
        top_p = top_p or self.top_p
        top_k = top_k or self.top_k

        if prompt:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length // 2,
            ).to(self.device)
        else:
            # Start from a single BOS/EOS seed and let generate expand via
            # num_return_sequences to avoid decoder padding warnings.
            start_token_id = self.tokenizer.bos_token_id or self.tokenizer.eos_token_id
            inputs = {
                "input_ids": torch.tensor(
                    [[start_token_id]],
                ).to(self.device)
            }
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

        output_ids = self.model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=True,
            num_return_sequences=num_return_sequences,
            repetition_penalty=1.2,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        texts = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        self.train()
        return texts

    @torch.no_grad()
    def generate_batch(
        self,
        batch_size: int = 8,
        prompt: str = "",
        max_length: Optional[int] = None,
    ) -> List[str]:
        """Generate a batch of text samples for adversarial training.

        Args:
            batch_size: number of samples to generate
            prompt: optional conditioning prompt
            max_length: maximum sequence length

        Returns:
            list of generated text strings
        """
        return self.generate_sample(
            prompt=prompt,
            max_length=max_length,
            num_return_sequences=batch_size,
        )

    # ─────────────────────────────────────────────────────────────────
    # Gumbel-Softmax generation (for differentiable path)
    # ─────────────────────────────────────────────────────────────────
    def generate_soft(
        self,
        input_ids: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        tau: float = 1.0,
        max_new_tokens: int = 50,
    ) -> torch.Tensor:
        """Generate soft (differentiable) token distributions via Gumbel-Softmax.

        This enables gradient flow through discrete token selection,
        following the Gumbel-Softmax relaxation (Jang et al., 2017).

        Args:
            input_ids: seed token ids [B, L_seed]
            noise: noise vector [B, noise_dim]
            tau: Gumbel-Softmax temperature
            max_new_tokens: number of new tokens to generate

        Returns:
            soft token distributions [B, L_seed + max_new_tokens, V]
        """
        batch_size = input_ids.size(0)
        vocab_size = self.model.config.vocab_size

        # Get initial embeddings
        if noise is not None:
            noise_emb = self.noise_proj(noise).unsqueeze(1)
            inputs_embeds = self.model.transformer.wte(input_ids)
            current_embeds = torch.cat([noise_emb, inputs_embeds], dim=1)
        else:
            current_embeds = self.model.transformer.wte(input_ids)

        all_soft_tokens = []

        for _ in range(max_new_tokens):
            outputs = self.model(inputs_embeds=current_embeds)
            next_logits = outputs.logits[:, -1, :]  # [B, V]

            # Gumbel-Softmax
            soft_token = F.gumbel_softmax(next_logits, tau=tau, hard=False)  # [B, V]
            all_soft_tokens.append(soft_token)

            # Compute next embedding as weighted sum
            next_embed = soft_token @ self.model.transformer.wte.weight  # [B, H]
            current_embeds = torch.cat(
                [current_embeds, next_embed.unsqueeze(1)], dim=1
            )

        return torch.stack(all_soft_tokens, dim=1)  # [B, max_new_tokens, V]

    # ─────────────────────────────────────────────────────────────────
    # Utility
    # ─────────────────────────────────────────────────────────────────
    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_base(self):
        """Freeze GPT-2 base weights (train only noise projector + LM head)."""
        for param in self.model.transformer.parameters():
            param.requires_grad = False

    def unfreeze_base(self):
        """Unfreeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = True
