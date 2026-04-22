"""
AgentTextGAN — Training Script
================================
Trains the AgentTextGAN model on real PubMed abstracts.

This script handles the full pipeline:
  1. Load PubMed data from Kaggle (bonhart/pubmed-abstracts)
  2. Initialize Generator (DistilGPT-2), Discriminator (DistilBERT), Agent
  3. MLE pre-training of generator
  4. Pre-training of discriminator
  5. Adversarial training with diversity-augmented loss
  6. Periodic evaluation and checkpointing

Usage:
    python train.py
"""

import os
import sys
import time
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from loguru import logger
from transformers import AutoTokenizer

from config.config import Config, get_demo_config
from models.generator import AgentTextGenerator
from models.discriminator import BERTDiscriminator
from agents.diversity_agent import LocalDiversityScorer, HybridDiversityAgent
from data.dataset import get_dataloader
from training.losses import (
    adversarial_loss_d,
    adversarial_loss_g,
    compute_total_loss,
    feature_matching_loss,
    lambda_cosine_schedule,
)
from evaluation.metrics import compute_distinct_n, compute_self_bleu
from utils.helpers import set_seed, setup_logging, get_device, format_metrics, save_checkpoint


# ═══════════════════════════════════════════════════════════════════════
# Training Configuration
# ═══════════════════════════════════════════════════════════════════════

# Adjust these for your hardware
MAX_SAMPLES = 500           # Number of PubMed abstracts to use
BATCH_SIZE = 4              # Batch size (reduce if OOM)
MAX_SEQ_LEN = 64            # Sequence length
GEN_MODEL = "distilgpt2"    # Generator backbone
DISC_MODEL = "distilbert-base-uncased"  # Discriminator backbone

# Training schedule
NUM_EPOCHS = 2              # Adversarial training epochs
PRETRAIN_GEN_STEPS = 50     # Generator MLE pre-training steps
PRETRAIN_DISC_STEPS = 50    # Discriminator pre-training steps
GEN_BATCH_SIZE = 4          # Samples generated per adversarial step

# Loss weights
LAMBDA_MAX = 0.3            # Max diversity weight
BETA = 0.1                  # Paraphraser weight
LAMBDA_WARMUP_STEPS = 200   # Steps to ramp up lambda

# Logging
LOG_EVERY = 20              # Log metrics every N steps
EVAL_EVERY = 100            # Run eval every N steps
SAVE_EVERY_EPOCH = True     # Save checkpoint each epoch


def main():
    """Run the full training pipeline."""

    # ── Setup ──────────────────────────────────────────────────────
    setup_logging(log_dir="logs")
    set_seed(42)
    device = get_device()
    logger.info(f"Device: {device}")

    # ── Create output dirs ────────────────────────────────────────
    Path("checkpoints").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    # ═══════════════════════════════════════════════════════════════
    # 1. Load PubMed Data
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 1: Loading PubMed abstracts")
    logger.info("=" * 60)

    train_loader, val_loader, test_loader = get_dataloader(
        tokenizer_name=GEN_MODEL,
        max_length=MAX_SEQ_LEN,
        batch_size=BATCH_SIZE,
        max_samples=MAX_SAMPLES,
    )
    logger.info("Data loaded successfully!")

    # Collect some reference texts for evaluation
    val_texts = []
    for batch in val_loader:
        val_texts.extend(batch["texts"])
    logger.info(f"Validation texts: {len(val_texts)}")

    # ═══════════════════════════════════════════════════════════════
    # 2. Initialize Models
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 2: Initializing models")
    logger.info("=" * 60)

    # Generator
    generator = AgentTextGenerator(
        model_name=GEN_MODEL,
        max_length=MAX_SEQ_LEN,
        temperature=0.9,
        top_p=0.92,
        device=str(device),
    )
    logger.info(f"Generator: {GEN_MODEL} ({generator.get_num_params():,} params)")

    # Discriminator
    discriminator = BERTDiscriminator(
        model_name=DISC_MODEL,
        hidden_dim=256,
        dropout=0.3,
        use_spectral_norm=True,
        device=str(device),
    )
    logger.info(f"Discriminator: {DISC_MODEL} ({discriminator.get_num_params():,} params)")

    # Diversity Agent (local scoring, no API needed)
    scorer = LocalDiversityScorer(
        sentence_model_name="all-MiniLM-L6-v2",
        use_multiscale=True,
        device=str(device),
    )
    agent = HybridDiversityAgent(local_scorer=scorer, scoring_mode="local")
    logger.info("Diversity Agent: local (BERTScore + Distinct-n)")

    # Optimizers
    gen_optimizer = optim.AdamW(generator.parameters(), lr=5e-5, weight_decay=0.01)
    disc_optimizer = optim.AdamW(discriminator.parameters(), lr=2e-5, weight_decay=0.01)

    # ═══════════════════════════════════════════════════════════════
    # 3. MLE Pre-train Generator
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 3: MLE Pre-training Generator")
    logger.info("=" * 60)

    generator.train()
    pretrain_losses = []
    step = 0

    for batch in cycle_loader(train_loader):
        if step >= PRETRAIN_GEN_STEPS:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        gen_optimizer.zero_grad()
        result = generator(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        loss = result["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        gen_optimizer.step()

        pretrain_losses.append(loss.item())
        step += 1

        if step % 50 == 0:
            avg = sum(pretrain_losses[-50:]) / min(50, len(pretrain_losses))
            logger.info(f"  Gen pretrain step {step}/{PRETRAIN_GEN_STEPS} | loss: {avg:.4f}")

    avg_loss = sum(pretrain_losses) / len(pretrain_losses)
    logger.info(f"Generator pre-training done. Avg loss: {avg_loss:.4f}")

    # Test generation after pre-training
    samples = generator.generate_sample(prompt="The study", num_return_sequences=2)
    for i, s in enumerate(samples):
        logger.info(f"  Sample {i+1}: {s[:150]}...")

    # ═══════════════════════════════════════════════════════════════
    # 4. Pre-train Discriminator
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 4: Pre-training Discriminator")
    logger.info("=" * 60)

    discriminator.train()
    disc_pretrain_losses = []
    step = 0

    for batch in cycle_loader(train_loader):
        if step >= PRETRAIN_DISC_STEPS:
            break

        real_texts = batch["texts"]

        # Generate fake samples
        with torch.no_grad():
            fake_texts = generator.generate_batch(batch_size=len(real_texts))

        # Tokenize for discriminator
        real_enc = discriminator.tokenizer(
            real_texts, padding=True, truncation=True,
            max_length=MAX_SEQ_LEN, return_tensors="pt",
        ).to(device)
        fake_enc = discriminator.tokenizer(
            fake_texts, padding=True, truncation=True,
            max_length=MAX_SEQ_LEN, return_tensors="pt",
        ).to(device)

        disc_optimizer.zero_grad()

        real_out = discriminator(real_enc["input_ids"], real_enc["attention_mask"])
        fake_out = discriminator(fake_enc["input_ids"], fake_enc["attention_mask"])

        d_loss = adversarial_loss_d(real_out["logits"], fake_out["logits"], label_smoothing=0.1)
        d_loss.backward()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
        disc_optimizer.step()

        disc_pretrain_losses.append(d_loss.item())
        step += 1

        if step % 50 == 0:
            avg = sum(disc_pretrain_losses[-50:]) / min(50, len(disc_pretrain_losses))
            real_acc = (real_out["probs"] > 0.5).float().mean().item()
            fake_acc = (fake_out["probs"] < 0.5).float().mean().item()
            logger.info(
                f"  Disc pretrain step {step}/{PRETRAIN_DISC_STEPS} | "
                f"loss: {avg:.4f} | real_acc: {real_acc:.3f} | fake_acc: {fake_acc:.3f}"
            )

    logger.info(f"Discriminator pre-training done. Avg loss: {sum(disc_pretrain_losses)/len(disc_pretrain_losses):.4f}")

    # ═══════════════════════════════════════════════════════════════
    # 5. Adversarial Training (Algorithm 1)
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 5: Adversarial Training with Diversity-Augmented Loss")
    logger.info("=" * 60)

    # Training history
    history = {
        "steps": [], "d_losses": [], "g_losses": [],
        "diversity_scores": [], "d_real_acc": [], "d_fake_acc": [],
        "lambda_values": [],
    }

    global_step = 0
    total_steps = NUM_EPOCHS * len(train_loader)

    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()
        epoch_metrics = {"d_loss": [], "g_loss": [], "diversity": []}

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for batch in pbar:
            real_texts = batch["texts"]
            generator.train()
            discriminator.train()

            # ── Generate fake samples ─────────────────────────────
            with torch.no_grad():
                fake_texts = generator.generate_batch(batch_size=GEN_BATCH_SIZE)

            # ── Update Discriminator ──────────────────────────────
            real_enc = discriminator.tokenizer(
                real_texts, padding=True, truncation=True,
                max_length=MAX_SEQ_LEN, return_tensors="pt",
            ).to(device)
            fake_enc = discriminator.tokenizer(
                fake_texts, padding=True, truncation=True,
                max_length=MAX_SEQ_LEN, return_tensors="pt",
            ).to(device)

            disc_optimizer.zero_grad()
            real_out = discriminator(real_enc["input_ids"], real_enc["attention_mask"], return_features=True)
            fake_out = discriminator(fake_enc["input_ids"], fake_enc["attention_mask"], return_features=True)

            d_loss = adversarial_loss_d(real_out["logits"], fake_out["logits"], label_smoothing=0.1)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
            disc_optimizer.step()

            d_real_acc = (real_out["probs"] > 0.5).float().mean().item()
            d_fake_acc = (fake_out["probs"] < 0.5).float().mean().item()

            # ── Score Diversity ────────────────────────────────────
            diversity_score = agent.score_diversity(fake_texts)

            # ── λ annealing ────────────────────────────────────────
            current_lambda = lambda_cosine_schedule(
                step=global_step,
                total_steps=total_steps,
                lambda_max=LAMBDA_MAX,
                warmup_steps=LAMBDA_WARMUP_STEPS,
            )

            # ── Update Generator ──────────────────────────────────
            # Re-forward fakes through discriminator (fresh graph)
            fake_enc2 = discriminator.tokenizer(
                fake_texts, padding=True, truncation=True,
                max_length=MAX_SEQ_LEN, return_tensors="pt",
            ).to(device)
            fake_out2 = discriminator(fake_enc2["input_ids"], fake_enc2["attention_mask"], return_features=True)

            gen_adv_loss = adversarial_loss_g(fake_out2["logits"])
            fm_loss = feature_matching_loss(real_out["features"].detach(), fake_out2["features"])

            g_total = compute_total_loss(
                gen_adv_loss=gen_adv_loss,
                diversity_score=diversity_score,
                lambda_div=current_lambda,
                feature_match_loss=fm_loss,
            )

            gen_optimizer.zero_grad()
            g_total.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            gen_optimizer.step()

            # ── Record metrics ────────────────────────────────────
            global_step += 1
            epoch_metrics["d_loss"].append(d_loss.item())
            epoch_metrics["g_loss"].append(g_total.item())
            epoch_metrics["diversity"].append(diversity_score)

            history["steps"].append(global_step)
            history["d_losses"].append(d_loss.item())
            history["g_losses"].append(g_total.item())
            history["diversity_scores"].append(diversity_score)
            history["d_real_acc"].append(d_real_acc)
            history["d_fake_acc"].append(d_fake_acc)
            history["lambda_values"].append(current_lambda)

            pbar.set_postfix({
                "D": f"{d_loss.item():.3f}",
                "G": f"{g_total.item():.3f}",
                "Div": f"{diversity_score:.3f}",
                "λ": f"{current_lambda:.3f}",
            })

            # ── Periodic logging ──────────────────────────────────
            if global_step % LOG_EVERY == 0:
                logger.info(
                    f"Step {global_step} | D_loss: {d_loss.item():.4f} | "
                    f"G_loss: {g_total.item():.4f} | Div: {diversity_score:.4f} | "
                    f"D_acc(R/F): {d_real_acc:.3f}/{d_fake_acc:.3f} | λ: {current_lambda:.4f}"
                )

            # ── Periodic evaluation ──────────────────────────────
            if global_step % EVAL_EVERY == 0:
                logger.info("--- Quick evaluation ---")
                eval_texts = generator.generate_batch(batch_size=20)
                d1 = compute_distinct_n(eval_texts, 1)
                d2 = compute_distinct_n(eval_texts, 2)
                self_bleu = compute_self_bleu(eval_texts, sample_size=20)
                div = agent.score_diversity(eval_texts)
                logger.info(
                    f"  Distinct-1: {d1:.4f} | Distinct-2: {d2:.4f} | "
                    f"Self-BLEU: {self_bleu:.4f} | Diversity: {div:.4f}"
                )
                logger.info(f"  Sample: {eval_texts[0][:200]}...")

        # ── End of epoch ──────────────────────────────────────────
        epoch_time = time.time() - epoch_start
        avg_d = sum(epoch_metrics["d_loss"]) / len(epoch_metrics["d_loss"])
        avg_g = sum(epoch_metrics["g_loss"]) / len(epoch_metrics["g_loss"])
        avg_div = sum(epoch_metrics["diversity"]) / len(epoch_metrics["diversity"])

        logger.info(
            f"\nEpoch {epoch+1}/{NUM_EPOCHS} done ({epoch_time:.1f}s) | "
            f"Avg D_loss: {avg_d:.4f} | Avg G_loss: {avg_g:.4f} | Avg Div: {avg_div:.4f}"
        )

        # Save checkpoint
        if SAVE_EVERY_EPOCH:
            save_checkpoint(
                generator=generator,
                discriminator=discriminator,
                gen_optimizer=gen_optimizer,
                disc_optimizer=disc_optimizer,
                epoch=epoch + 1,
                step=global_step,
                metrics={"d_loss": avg_d, "g_loss": avg_g, "diversity": avg_div},
                checkpoint_dir="checkpoints",
            )

        # Generate samples
        logger.info("Generated samples after epoch:")
        samples = generator.generate_batch(batch_size=5)
        for i, s in enumerate(samples, 1):
            logger.info(f"  [{i}] {s[:200]}")

    # ═══════════════════════════════════════════════════════════════
    # 6. Final Evaluation
    # ═══════════════════════════════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 6: Final Evaluation")
    logger.info("=" * 60)

    generator.eval()
    final_texts = generator.generate_batch(batch_size=50)

    d1 = compute_distinct_n(final_texts, 1)
    d2 = compute_distinct_n(final_texts, 2)
    self_bleu = compute_self_bleu(final_texts, sample_size=50)
    div_scores = agent.get_detailed_scores(final_texts)

    final_results = {
        "distinct_1": d1,
        "distinct_2": d2,
        "self_bleu": self_bleu,
        **div_scores,
        "total_training_steps": global_step,
        "epochs": NUM_EPOCHS,
        "dataset_size": MAX_SAMPLES,
    }

    logger.info(f"Final Results: {format_metrics(final_results)}")

    # Save results
    with open("outputs/training_results.json", "w") as f:
        json.dump(final_results, f, indent=2)

    # Save training history
    with open("outputs/training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Results saved to outputs/")

    # Print final samples
    logger.info("\nFinal Generated Samples:")
    for i, s in enumerate(final_texts[:10], 1):
        logger.info(f"  [{i}] {s[:250]}")

    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 60)


def cycle_loader(loader):
    """Endlessly cycle through a DataLoader."""
    while True:
        for batch in loader:
            yield batch


if __name__ == "__main__":
    main()
