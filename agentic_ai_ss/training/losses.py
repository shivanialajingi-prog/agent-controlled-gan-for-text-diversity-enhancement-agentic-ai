"""
AgentTextGAN — Loss Functions
==============================
Custom loss functions implementing the Diversity-Augmented Adversarial
Loss from the AgentTextGAN technical report.

Losses:
  1. Standard adversarial loss (Eq. 1)
  2. Diversity-augmented generator loss (Eq. 3)
  3. Paraphraser augmentation loss (Eq. 4)
  4. Full combined objective (Eq. 5)
  5. λ cosine annealing schedule (Enhancement 1)

Reference: §3.3.1–3.3.5 of the technical report.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════
# 1. Standard Adversarial Loss (Eq. 1)
# ═══════════════════════════════════════════════════════════════════════

def adversarial_loss_d(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    label_smoothing: float = 0.1,
) -> torch.Tensor:
    """Compute discriminator adversarial loss.

    L_D = -E[log D(x)] - E[log(1 - D(G(z)))]

    With label smoothing for training stability:
      real labels → 1 - ε,  fake labels → ε

    Args:
        real_logits: discriminator output on real data [B, 1]
        fake_logits: discriminator output on fake data [B, 1]
        label_smoothing: smoothing factor (0.0 = no smoothing)

    Returns:
        discriminator loss scalar
    """
    real_labels = torch.ones_like(real_logits) * (1.0 - label_smoothing)
    fake_labels = torch.zeros_like(fake_logits) + label_smoothing

    real_loss = F.binary_cross_entropy_with_logits(real_logits, real_labels)
    fake_loss = F.binary_cross_entropy_with_logits(fake_logits, fake_labels)

    return (real_loss + fake_loss) / 2.0


def adversarial_loss_g(
    fake_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute generator adversarial loss.

    L_G = -E[log D(G(z))]

    The generator wants the discriminator to classify fakes as real.

    Args:
        fake_logits: discriminator output on generated data [B, 1]

    Returns:
        generator adversarial loss scalar
    """
    real_labels = torch.ones_like(fake_logits)
    return F.binary_cross_entropy_with_logits(fake_logits, real_labels)


# ═══════════════════════════════════════════════════════════════════════
# 2. Feature Matching Loss (auxiliary)
# ═══════════════════════════════════════════════════════════════════════

def feature_matching_loss(
    real_features: torch.Tensor,
    fake_features: torch.Tensor,
) -> torch.Tensor:
    """Feature matching loss: match statistics of discriminator features.

    L_FM = ||E[f(x)] - E[f(G(z))]||_2^2

    Args:
        real_features: discriminator intermediate features on real data
        fake_features: discriminator intermediate features on fake data

    Returns:
        feature matching loss scalar
    """
    return F.mse_loss(fake_features.mean(0), real_features.mean(0))


# ═══════════════════════════════════════════════════════════════════════
# 3. Diversity-Augmented Generator Loss (Eq. 3)
# ═══════════════════════════════════════════════════════════════════════

def diversity_augmented_loss(
    gen_adv_loss: torch.Tensor,
    diversity_score: float,
    lambda_div: float = 0.3,
) -> torch.Tensor:
    """Diversity-augmented generator loss.

    L_G = L_adv - λ · S_div(B)

    The negative sign on diversity encourages the generator to
    maximize diversity (minimize negative diversity).

    Args:
        gen_adv_loss: adversarial generator loss
        diversity_score: diversity score from agent (scalar in [0,1])
        lambda_div: diversity weight

    Returns:
        augmented generator loss
    """
    # diversity_score is a reward → subtract from loss (maximize diversity)
    return gen_adv_loss - lambda_div * diversity_score


# ═══════════════════════════════════════════════════════════════════════
# 4. Paraphraser Augmentation Loss (Eq. 4)
# ═══════════════════════════════════════════════════════════════════════

def paraphraser_augmentation_loss(
    para_logits: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Paraphraser augmentation loss.

    L_aug = β · E[log D(A_para(x̂))]

    Paraphrased samples should also fool the discriminator,
    providing additional gradient signal.

    Args:
        para_logits: discriminator output on paraphrased samples [B, 1]
        beta: augmentation weight

    Returns:
        augmentation loss scalar
    """
    real_labels = torch.ones_like(para_logits)
    loss = F.binary_cross_entropy_with_logits(para_logits, real_labels)
    return beta * loss


# ═══════════════════════════════════════════════════════════════════════
# 5. Full Combined Objective (Eq. 5)
# ═══════════════════════════════════════════════════════════════════════

def compute_total_loss(
    gen_adv_loss: torch.Tensor,
    diversity_score: float,
    lambda_div: float = 0.3,
    para_logits: Optional[torch.Tensor] = None,
    beta: float = 0.1,
    feature_match_loss: Optional[torch.Tensor] = None,
    fm_weight: float = 0.1,
) -> torch.Tensor:
    """Compute the total generator loss (Eq. 5).

    L_total = L_GAN - λ · S_div(B) + β · L_aug [+ γ · L_FM]

    Args:
        gen_adv_loss: adversarial generator loss
        diversity_score: diversity score from agent
        lambda_div: diversity weight
        para_logits: discriminator output on paraphrased samples (optional)
        beta: paraphraser augmentation weight
        feature_match_loss: feature matching loss (optional)
        fm_weight: feature matching weight

    Returns:
        total generator loss scalar
    """
    total = diversity_augmented_loss(gen_adv_loss, diversity_score, lambda_div)

    if para_logits is not None:
        total = total + paraphraser_augmentation_loss(para_logits, beta)

    if feature_match_loss is not None:
        total = total + fm_weight * feature_match_loss

    return total


# ═══════════════════════════════════════════════════════════════════════
# 6. λ Schedule (Enhancement 1: Cosine Annealing)
# ═══════════════════════════════════════════════════════════════════════

def lambda_cosine_schedule(
    step: int,
    total_steps: int,
    lambda_max: float = 0.3,
    warmup_steps: int = 500,
) -> float:
    """Cosine annealing schedule for diversity weight λ.

    λ(t) = λ_max * (1 - cos(π * t / T)) / 2

    Starts at 0, ramps up to λ_max via cosine curve.
    This lets the GAN stabilize early before diversity pressure increases.

    Args:
        step: current training step
        total_steps: total number of training steps for warmup
        lambda_max: maximum λ value
        warmup_steps: steps over which to anneal

    Returns:
        current λ value
    """
    if step >= warmup_steps:
        return lambda_max

    progress = step / warmup_steps
    return lambda_max * (1.0 - math.cos(math.pi * progress)) / 2.0


# ═══════════════════════════════════════════════════════════════════════
# 7. MLE Pre-training Loss
# ═══════════════════════════════════════════════════════════════════════

def mle_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard MLE (cross-entropy) loss for generator pre-training.

    Args:
        logits: model output logits [B, L, V]
        targets: target token ids [B, L]
        ignore_index: index to ignore in loss computation

    Returns:
        cross-entropy loss scalar
    """
    vocab_size = logits.size(-1)
    logits = logits.reshape(-1, vocab_size)
    targets = targets.reshape(-1)
    return F.cross_entropy(logits, targets, ignore_index=ignore_index)
