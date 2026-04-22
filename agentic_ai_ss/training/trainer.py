"""
AgentTextGAN — Training Loop
==============================
Complete training pipeline implementing Algorithm 1 from the report:

  1. Pre-train Generator G_θ via MLE
  2. Pre-train Discriminator D_φ on real + MLE-generated samples
  3. Adversarial training loop with:
     • Discriminator updates (L_GAN)
     • Diversity scoring (S_div via LLM Agent)
     • Generator updates (L_total = L_GAN - λ·S_div + β·L_aug)
     • Periodic paraphraser injection

Enhancements:
  1. λ cosine annealing schedule
  4. Replay buffer for high-diversity samples

Reference: §5.4 and Algorithm 1 of the technical report.
"""

from __future__ import annotations

import time
import random
from collections import deque
from typing import Dict, List, Optional, Any, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from loguru import logger

from config.config import Config
from models.generator import AgentTextGenerator
from models.discriminator import BERTDiscriminator
from agents.diversity_agent import HybridDiversityAgent, LocalDiversityScorer
from training.losses import (
    adversarial_loss_d,
    adversarial_loss_g,
    compute_total_loss,
    feature_matching_loss,
    lambda_cosine_schedule,
    mle_loss,
)
from evaluation.metrics import evaluate_all
from utils.helpers import save_checkpoint, format_metrics


# ═══════════════════════════════════════════════════════════════════════
# Replay Buffer (Enhancement 4)
# ═══════════════════════════════════════════════════════════════════════

class ReplayBuffer:
    """Replay buffer for storing high-diversity generated samples.

    Prevents catastrophic forgetting of diverse generation modes
    by mixing historical high-diversity samples into training batches.
    """

    def __init__(self, max_size: int = 1000):
        self.buffer: deque = deque(maxlen=max_size)
        self.diversity_scores: deque = deque(maxlen=max_size)

    def add(self, texts: List[str], diversity_score: float):
        """Add generated texts and their diversity score to the buffer."""
        for text in texts:
            self.buffer.append(text)
            self.diversity_scores.append(diversity_score)

    def sample(self, n: int) -> List[str]:
        """Sample n texts from the buffer, weighted by diversity score.

        Higher diversity samples are more likely to be sampled.
        """
        if len(self.buffer) == 0:
            return []

        n = min(n, len(self.buffer))

        # Weight by diversity score
        scores = list(self.diversity_scores)
        total = sum(scores)
        if total == 0:
            weights = [1.0 / len(scores)] * len(scores)
        else:
            weights = [s / total for s in scores]

        indices = random.choices(range(len(self.buffer)), weights=weights, k=n)
        return [self.buffer[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)


# ═══════════════════════════════════════════════════════════════════════
# Training History (for UI integration)
# ═══════════════════════════════════════════════════════════════════════

class TrainingHistory:
    """Stores training metrics for visualization."""

    def __init__(self):
        self.steps: List[int] = []
        self.d_losses: List[float] = []
        self.g_losses: List[float] = []
        self.diversity_scores: List[float] = []
        self.d_real_acc: List[float] = []
        self.d_fake_acc: List[float] = []
        self.lambda_values: List[float] = []
        self.generated_samples: List[List[str]] = []
        self.eval_results: List[Dict[str, float]] = []
        self.epoch_times: List[float] = []

    def add_step(self, step: int, d_loss: float, g_loss: float,
                 diversity: float, d_real_acc: float, d_fake_acc: float,
                 lambda_val: float):
        """Record metrics for a training step."""
        self.steps.append(step)
        self.d_losses.append(d_loss)
        self.g_losses.append(g_loss)
        self.diversity_scores.append(diversity)
        self.d_real_acc.append(d_real_acc)
        self.d_fake_acc.append(d_fake_acc)
        self.lambda_values.append(lambda_val)

    def to_dict(self) -> Dict[str, Any]:
        """Convert history to a serializable dict."""
        return {
            "steps": self.steps,
            "d_losses": self.d_losses,
            "g_losses": self.g_losses,
            "diversity_scores": self.diversity_scores,
            "d_real_acc": self.d_real_acc,
            "d_fake_acc": self.d_fake_acc,
            "lambda_values": self.lambda_values,
        }


# ═══════════════════════════════════════════════════════════════════════
# Main Trainer
# ═══════════════════════════════════════════════════════════════════════

class AgentTextGANTrainer:
    """Complete training pipeline for AgentTextGAN.

    Implements Algorithm 1 from the technical report with
    all enhancements (λ-annealing, replay buffer, spectral norm).
    """

    def __init__(
        self,
        config: Config,
        generator: AgentTextGenerator,
        discriminator: BERTDiscriminator,
        agent: HybridDiversityAgent,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ):
        self.config = config
        self.generator = generator
        self.discriminator = discriminator
        self.agent = agent
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = generator.device

        # ── Optimizers ────────────────────────────────────────────
        self.gen_optimizer = optim.AdamW(
            generator.parameters(),
            lr=config.generator.learning_rate,
            weight_decay=config.generator.weight_decay,
        )
        self.disc_optimizer = optim.AdamW(
            discriminator.parameters(),
            lr=config.discriminator.learning_rate,
            weight_decay=config.discriminator.weight_decay,
        )

        # ── Learning rate schedulers ──────────────────────────────
        self.gen_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.gen_optimizer,
            T_max=config.training.num_epochs,
        )
        self.disc_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.disc_optimizer,
            T_max=config.training.num_epochs,
        )

        # ── Replay buffer (Enhancement 4) ────────────────────────
        self.replay_buffer = None
        if config.training.use_replay_buffer:
            self.replay_buffer = ReplayBuffer(
                max_size=config.training.replay_buffer_size
            )

        # ── Training state ────────────────────────────────────────
        self.global_step = 0
        self.epoch = 0
        self.history = TrainingHistory()

        # ── Best metrics tracking ────────────────────────────────
        self.best_diversity = 0.0
        self.best_epoch = 0

    # ─────────────────────────────────────────────────────────────────
    # Phase 1: MLE Pre-training
    # ─────────────────────────────────────────────────────────────────
    def pretrain_generator(self, num_steps: Optional[int] = None):
        """Pre-train generator via MLE on real data.

        This gives the generator a reasonable starting point
        before adversarial training begins.

        Args:
            num_steps: number of pre-training steps
        """
        num_steps = num_steps or self.config.training.pretrain_gen_steps
        self.generator.train()

        logger.info(f"Pre-training Generator for {num_steps} steps...")
        step = 0
        total_loss = 0.0

        for batch in self._cycle_loader(self.train_loader):
            if step >= num_steps:
                break

            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            self.gen_optimizer.zero_grad()
            result = self.generator(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            loss = result["loss"]
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.generator.parameters(),
                self.config.training.max_grad_norm,
            )
            self.gen_optimizer.step()

            total_loss += loss.item()
            step += 1

            if step % 100 == 0:
                avg_loss = total_loss / step
                logger.info(f"  Gen pretrain step {step}/{num_steps}, loss: {avg_loss:.4f}")

        logger.info(f"Generator pre-training complete. Avg loss: {total_loss/max(step,1):.4f}")

    def pretrain_discriminator(self, num_steps: Optional[int] = None):
        """Pre-train discriminator on real + MLE-generated samples.

        Args:
            num_steps: number of pre-training steps
        """
        num_steps = num_steps or self.config.training.pretrain_disc_steps
        self.discriminator.train()

        logger.info(f"Pre-training Discriminator for {num_steps} steps...")
        step = 0
        total_loss = 0.0

        for batch in self._cycle_loader(self.train_loader):
            if step >= num_steps:
                break

            real_texts = batch["texts"]

            # Generate fake samples
            with torch.no_grad():
                fake_texts = self.generator.generate_batch(
                    batch_size=len(real_texts),
                )

            # Tokenize for discriminator
            real_enc = self.discriminator.tokenizer(
                real_texts, padding=True, truncation=True,
                max_length=self.config.data.max_seq_length,
                return_tensors="pt",
            ).to(self.device)

            fake_enc = self.discriminator.tokenizer(
                fake_texts, padding=True, truncation=True,
                max_length=self.config.data.max_seq_length,
                return_tensors="pt",
            ).to(self.device)

            self.disc_optimizer.zero_grad()

            real_result = self.discriminator(
                real_enc["input_ids"], real_enc["attention_mask"]
            )
            fake_result = self.discriminator(
                fake_enc["input_ids"], fake_enc["attention_mask"]
            )

            loss = adversarial_loss_d(
                real_result["logits"],
                fake_result["logits"],
                label_smoothing=self.config.discriminator.label_smoothing,
            )
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(),
                self.config.training.max_grad_norm,
            )
            self.disc_optimizer.step()

            total_loss += loss.item()
            step += 1

            if step % 100 == 0:
                avg_loss = total_loss / step
                logger.info(f"  Disc pretrain step {step}/{num_steps}, loss: {avg_loss:.4f}")

        logger.info(f"Discriminator pre-training complete. Avg loss: {total_loss/max(step,1):.4f}")

    # ─────────────────────────────────────────────────────────────────
    # Phase 2: Adversarial Training
    # ─────────────────────────────────────────────────────────────────
    def train_step(
        self,
        real_texts: List[str],
    ) -> Dict[str, float]:
        """Execute one adversarial training step.

        1. Update Discriminator
        2. Generate fake samples
        3. Score diversity
        4. Optional: paraphrase and inject
        5. Update Generator with total loss

        Args:
            real_texts: batch of real text samples

        Returns:
            dict of step metrics
        """
        self.generator.train()
        self.discriminator.train()

        batch_size = self.config.training.gen_batch_size

        # ── Step 1: Generate fake samples ────────────────────────
        with torch.no_grad():
            fake_texts = self.generator.generate_batch(batch_size=batch_size)

        # ── Step 2: Update Discriminator ─────────────────────────
        for _ in range(self.config.training.disc_steps_per_gen):
            real_enc = self.discriminator.tokenizer(
                real_texts, padding=True, truncation=True,
                max_length=self.config.data.max_seq_length,
                return_tensors="pt",
            ).to(self.device)

            fake_enc = self.discriminator.tokenizer(
                fake_texts, padding=True, truncation=True,
                max_length=self.config.data.max_seq_length,
                return_tensors="pt",
            ).to(self.device)

            self.disc_optimizer.zero_grad()

            real_result = self.discriminator(
                real_enc["input_ids"], real_enc["attention_mask"],
                return_features=True,
            )
            fake_result = self.discriminator(
                fake_enc["input_ids"], fake_enc["attention_mask"],
                return_features=True,
            )

            d_loss = adversarial_loss_d(
                real_result["logits"],
                fake_result["logits"],
                label_smoothing=self.config.discriminator.label_smoothing,
            )
            d_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.discriminator.parameters(),
                self.config.training.max_grad_norm,
            )
            self.disc_optimizer.step()

        d_real_acc = (real_result["probs"] > 0.5).float().mean().item()
        d_fake_acc = (fake_result["probs"] < 0.5).float().mean().item()

        # ── Step 3: Score diversity ──────────────────────────────
        diversity_score = self.agent.score_diversity(fake_texts)

        # ── Step 4: Get current λ (annealing) ───────────────────
        current_lambda = lambda_cosine_schedule(
            step=self.global_step,
            total_steps=self.config.training.num_epochs * len(self.train_loader),
            lambda_max=self.config.training.lambda_max,
            warmup_steps=self.config.training.lambda_warmup_epochs * len(self.train_loader),
        )

        # ── Step 5: Paraphraser injection (every T steps) ───────
        use_paraphraser = (
            self.global_step > 0
            and self.global_step % self.config.agent.paraphrase_interval == 0
        )
        para_logits = None
        if use_paraphraser:
            top_p = min(self.config.agent.paraphrase_top_p, len(fake_texts))
            para_texts = self.agent.paraphrase_batch(fake_texts[:top_p])

            para_enc = self.discriminator.tokenizer(
                para_texts, padding=True, truncation=True,
                max_length=self.config.data.max_seq_length,
                return_tensors="pt",
            ).to(self.device)

            para_result = self.discriminator(
                para_enc["input_ids"], para_enc["attention_mask"]
            )
            para_logits = para_result["logits"]

        # ── Step 6: Update Generator ────────────────────────────
        # Re-forward fake through discriminator (fresh computation graph)
        fake_enc2 = self.discriminator.tokenizer(
            fake_texts, padding=True, truncation=True,
            max_length=self.config.data.max_seq_length,
            return_tensors="pt",
        ).to(self.device)

        fake_result2 = self.discriminator(
            fake_enc2["input_ids"], fake_enc2["attention_mask"],
            return_features=True,
        )

        gen_adv_loss = adversarial_loss_g(fake_result2["logits"])

        # Feature matching loss
        fm_loss = feature_matching_loss(
            real_result["features"].detach(),
            fake_result2["features"],
        )

        # Total generator loss
        g_total_loss = compute_total_loss(
            gen_adv_loss=gen_adv_loss,
            diversity_score=diversity_score,
            lambda_div=current_lambda,
            para_logits=para_logits,
            beta=self.config.training.beta,
            feature_match_loss=fm_loss,
        )

        self.gen_optimizer.zero_grad()
        g_total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.generator.parameters(),
            self.config.training.max_grad_norm,
        )
        self.gen_optimizer.step()

        # ── Step 7: Update replay buffer ────────────────────────
        if self.replay_buffer is not None:
            self.replay_buffer.add(fake_texts, diversity_score)

        self.global_step += 1

        return {
            "d_loss": d_loss.item(),
            "g_loss": g_total_loss.item(),
            "gen_adv_loss": gen_adv_loss.item(),
            "fm_loss": fm_loss.item(),
            "diversity_score": diversity_score,
            "d_real_acc": d_real_acc,
            "d_fake_acc": d_fake_acc,
            "lambda": current_lambda,
            "paraphrased": use_paraphraser,
        }

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch over the training data.

        Returns:
            dict of average epoch metrics
        """
        epoch_metrics = {
            "d_loss": [], "g_loss": [], "diversity_score": [],
            "d_real_acc": [], "d_fake_acc": [],
        }

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch + 1}/{self.config.training.num_epochs}",
            leave=True,
        )

        for batch in pbar:
            real_texts = batch["texts"]
            step_metrics = self.train_step(real_texts)

            for key in epoch_metrics:
                if key in step_metrics:
                    epoch_metrics[key].append(step_metrics[key])

            # Record to history
            self.history.add_step(
                step=self.global_step,
                d_loss=step_metrics["d_loss"],
                g_loss=step_metrics["g_loss"],
                diversity=step_metrics["diversity_score"],
                d_real_acc=step_metrics["d_real_acc"],
                d_fake_acc=step_metrics["d_fake_acc"],
                lambda_val=step_metrics["lambda"],
            )

            # Update progress bar
            pbar.set_postfix({
                "D_loss": f"{step_metrics['d_loss']:.3f}",
                "G_loss": f"{step_metrics['g_loss']:.3f}",
                "Div": f"{step_metrics['diversity_score']:.3f}",
                "λ": f"{step_metrics['lambda']:.3f}",
            })

            # Logging
            if self.global_step % self.config.training.log_every_n_steps == 0:
                logger.info(
                    f"Step {self.global_step}: "
                    f"D_loss={step_metrics['d_loss']:.4f}, "
                    f"G_loss={step_metrics['g_loss']:.4f}, "
                    f"Div={step_metrics['diversity_score']:.4f}, "
                    f"D_real_acc={step_metrics['d_real_acc']:.3f}, "
                    f"D_fake_acc={step_metrics['d_fake_acc']:.3f}, "
                    f"λ={step_metrics['lambda']:.4f}"
                )

        # Average epoch metrics
        avg_metrics = {k: sum(v) / max(len(v), 1) for k, v in epoch_metrics.items()}
        return avg_metrics

    def train(
        self,
        num_epochs: Optional[int] = None,
        pretrain: bool = True,
        callback=None,
    ) -> TrainingHistory:
        """Full training pipeline (Algorithm 1).

        Args:
            num_epochs: number of epochs (uses config if None)
            pretrain: whether to run MLE pre-training first
            callback: optional callback function(epoch, metrics)

        Returns:
            TrainingHistory with all recorded metrics
        """
        num_epochs = num_epochs or self.config.training.num_epochs
        logger.info("=" * 60)
        logger.info("Starting AgentTextGAN Training")
        logger.info("=" * 60)

        # ── Phase 1: Pre-training ────────────────────────────────
        if pretrain:
            logger.info("Phase 1: MLE Pre-training")
            self.pretrain_generator()
            self.pretrain_discriminator()
            logger.info("Pre-training complete.\n")

        # ── Phase 2: Adversarial Training ────────────────────────
        logger.info("Phase 2: Adversarial Training")

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            avg_metrics = self.train_epoch()
            epoch_time = time.time() - epoch_start
            self.history.epoch_times.append(epoch_time)

            # Learning rate step
            self.gen_scheduler.step()
            self.disc_scheduler.step()

            logger.info(
                f"\nEpoch {epoch + 1}/{num_epochs} complete ({epoch_time:.1f}s)\n"
                f"  {format_metrics(avg_metrics)}"
            )

            # ── Evaluation ────────────────────────────────────────
            if (epoch + 1) % self.config.training.save_every_n_epochs == 0:
                eval_metrics = self.evaluate()
                self.history.eval_results.append(eval_metrics)

                # Save checkpoint
                save_checkpoint(
                    generator=self.generator,
                    discriminator=self.discriminator,
                    gen_optimizer=self.gen_optimizer,
                    disc_optimizer=self.disc_optimizer,
                    epoch=epoch + 1,
                    step=self.global_step,
                    metrics=eval_metrics,
                    checkpoint_dir=str(self.config.checkpoint_path),
                )

                # Track best
                if avg_metrics.get("diversity_score", 0) > self.best_diversity:
                    self.best_diversity = avg_metrics["diversity_score"]
                    self.best_epoch = epoch + 1

            # Callback
            if callback:
                callback(epoch + 1, avg_metrics)

        logger.info(f"\nTraining complete! Best diversity: {self.best_diversity:.4f} (epoch {self.best_epoch})")
        return self.history

    # ─────────────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Evaluate the current model on validation data.

        Returns:
            dict of evaluation metrics
        """
        self.generator.eval()
        self.discriminator.eval()

        # Collect reference texts from validation set
        reference_texts = []
        if self.val_loader is not None:
            for batch in self.val_loader:
                reference_texts.extend(batch["texts"])
                if len(reference_texts) >= self.config.evaluation.num_eval_samples:
                    break
        reference_texts = reference_texts[:self.config.evaluation.num_eval_samples]

        if not reference_texts:
            logger.warning("No validation data available for evaluation.")
            return {}

        # Generate samples
        num_samples = min(
            self.config.evaluation.num_eval_samples,
            len(reference_texts),
        )
        generated_texts = self.generator.generate_batch(batch_size=num_samples)

        # Compute metrics
        results = evaluate_all(
            generated=generated_texts,
            references=reference_texts,
            compute_ppl=True,
            compute_fid_score=self.config.evaluation.compute_fid,
        )

        # Add diversity scoring
        div_scores = self.agent.get_detailed_scores(generated_texts)
        results.update({f"agent_{k}": v for k, v in div_scores.items()})

        logger.info(f"Evaluation results:\n  {format_metrics(results)}")

        self.generator.train()
        self.discriminator.train()
        return results

    # ─────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _cycle_loader(loader: DataLoader):
        """Endlessly cycle through a DataLoader."""
        while True:
            for batch in loader:
                yield batch
