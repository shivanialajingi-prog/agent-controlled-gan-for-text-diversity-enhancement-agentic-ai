"""
AgentTextGAN — CLI Entry Point
=================================
Command-line interface for training and evaluation.

Usage:
    python main.py --mode train --epochs 10
    python main.py --mode evaluate --checkpoint checkpoints/best.pt
    python main.py --mode generate --num_samples 20 --prompt "The study..."
"""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path

import torch
from loguru import logger

from config.config import Config, get_demo_config, get_full_config
from models.generator import AgentTextGenerator
from models.discriminator import BERTDiscriminator
from models.agent_textgan import AgentTextGAN
from agents.diversity_agent import LocalDiversityScorer, HybridDiversityAgent
from data.dataset import get_dataloader
from training.trainer import AgentTextGANTrainer
from evaluation.metrics import evaluate_all
from utils.helpers import set_seed, setup_logging, get_device, format_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="AgentTextGAN — Agent-Controlled GAN for Text Diversity Enhancement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "generate", "demo"],
        help="Operating mode",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="demo",
        choices=["demo", "full"],
        help="Configuration preset (demo=lightweight, full=research)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--lambda_max", type=float, default=None, help="Max diversity weight λ")
    parser.add_argument("--beta", type=float, default=None, help="Paraphraser weight β")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path")
    parser.add_argument("--num_samples", type=int, default=10, help="Samples to generate")
    parser.add_argument("--prompt", type=str, default="", help="Generation prompt")
    parser.add_argument("--max_samples", type=int, default=None, help="Max dataset samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_pretrain", action="store_true", help="Skip pre-training")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory")

    return parser.parse_args()


def main():
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────
    setup_logging()
    set_seed(args.seed)

    # ── Config ─────────────────────────────────────────────────────
    if args.config == "demo":
        config = get_demo_config()
    else:
        config = get_full_config()

    config.dataset = "pubmed"
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.data.batch_size = args.batch_size
    if args.lr:
        config.generator.learning_rate = args.lr
    if args.lambda_max is not None:
        config.training.lambda_max = args.lambda_max
    if args.beta is not None:
        config.training.beta = args.beta

    logger.info(f"Mode: {args.mode} | Dataset: pubmed | Config: {args.config}")

    # ── Mode: Train ────────────────────────────────────────────────
    if args.mode == "train":
        run_training(config, args)

    # ── Mode: Evaluate ─────────────────────────────────────────────
    elif args.mode == "evaluate":
        run_evaluation(config, args)

    # ── Mode: Generate ─────────────────────────────────────────────
    elif args.mode == "generate":
        run_generation(config, args)

    # ── Mode: Demo ─────────────────────────────────────────────────
    elif args.mode == "demo":
        run_demo(config, args)


def run_training(config: Config, args):
    """Run the full training pipeline."""
    logger.info("Initializing training pipeline...")

    # Data
    train_loader, val_loader, test_loader = get_dataloader(
        tokenizer_name=config.generator.model_name,
        max_length=config.data.max_seq_length,
        batch_size=config.data.batch_size,
        max_samples=args.max_samples,
    )

    # System
    system = AgentTextGAN(config)
    logger.info(f"System info: {system.get_system_info()}")

    # Trainer
    trainer = AgentTextGANTrainer(
        config=config,
        generator=system.generator,
        discriminator=system.discriminator,
        agent=system.agent,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    # Train
    history = trainer.train(
        pretrain=not args.no_pretrain,
    )

    # Final evaluation
    logger.info("\nRunning final evaluation on test set...")
    test_texts = []
    for batch in test_loader:
        test_texts.extend(batch["texts"])
        if len(test_texts) >= config.evaluation.num_eval_samples:
            break

    generated = system.generate(batch_size=len(test_texts))
    final_results = evaluate_all(generated, test_texts)
    logger.info(f"Final results: {format_metrics(final_results)}")

    # Save results
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "final_results.json", "w") as f:
        json.dump(final_results, f, indent=2)
    logger.info(f"Results saved to {output_path / 'final_results.json'}")


def run_evaluation(config: Config, args):
    """Evaluate a trained checkpoint."""
    if not args.checkpoint:
        logger.error("--checkpoint required for evaluation mode")
        sys.exit(1)

    system = AgentTextGAN(config)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=system.device)
    system.generator.load_state_dict(checkpoint["generator_state_dict"])
    system.discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    logger.info(f"Loaded checkpoint: {args.checkpoint}")

    # Load test data
    _, _, test_loader = get_dataloader(
        tokenizer_name=config.generator.model_name,
        max_length=config.data.max_seq_length,
        batch_size=config.data.batch_size,
        max_samples=args.max_samples,
    )

    test_texts = []
    for batch in test_loader:
        test_texts.extend(batch["texts"])
        if len(test_texts) >= config.evaluation.num_eval_samples:
            break

    generated = system.generate(batch_size=len(test_texts))
    results = evaluate_all(generated, test_texts)
    logger.info(f"Evaluation results:\n{format_metrics(results)}")


def run_generation(config: Config, args):
    """Generate text samples from a trained model."""
    system = AgentTextGAN(config)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=system.device)
        system.generator.load_state_dict(checkpoint["generator_state_dict"])
        logger.info(f"Loaded checkpoint: {args.checkpoint}")

    texts = system.generate(
        batch_size=args.num_samples,
        prompt=args.prompt,
    )

    print("\n" + "=" * 60)
    print("Generated Samples")
    print("=" * 60)
    for i, text in enumerate(texts, 1):
        print(f"\n[{i}] {text}")
    print("\n" + "=" * 60)

    # Diversity score
    div_scores = system.get_detailed_diversity(texts)
    print(f"\nDiversity Scores: {format_metrics(div_scores)}")


def run_demo(config: Config, args):
    """Quick demonstration of the system."""
    logger.info("Running AgentTextGAN demo...")

    config = get_demo_config()
    config.data.batch_size = 4
    if args.max_samples:
        config.data.pubmed_max_samples = args.max_samples

    system = AgentTextGAN(config)

    # Generate some samples
    print("\n" + "=" * 60)
    print("AgentTextGAN — Quick Demo")
    print("=" * 60)

    print("\n1. Generating biomedical text samples...")
    texts = system.generate(batch_size=5)
    for i, t in enumerate(texts, 1):
        print(f"   [{i}] {t[:150]}...")

    print("\n2. Scoring batch diversity...")
    scores = system.get_detailed_diversity(texts)
    for k, v in scores.items():
        print(f"   {k}: {v:.4f}")

    print("\n3. Discriminator predictions...")
    probs = system.discriminator.classify_texts(texts)
    for i, (t, p) in enumerate(zip(texts, probs), 1):
        label = "Real" if p > 0.5 else "Fake"
        print(f"   [{i}] {label} (p={p:.3f})")

    print("\nDemo complete! Run 'streamlit run app.py' for the full UI.")


if __name__ == "__main__":
    main()
