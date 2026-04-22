"""
AgentTextGAN — Utility Functions
==================================
Common utilities for training, checkpointing, logging, and reproducibility.
"""

from __future__ import annotations

import os
import random
import json
import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any
from loguru import logger
from datetime import datetime


def _to_json_serializable(value: Any) -> Any:
    """Convert common ML types to native JSON-safe Python values."""
    if isinstance(value, dict):
        return {k: _to_json_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries.

    Args:
        seed: random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Deterministic operations (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed}")


def get_device() -> torch.device:
    """Get the best available compute device.

    Returns:
        torch.device (cuda, mps, or cpu)
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


def setup_logging(log_dir: str = "logs", level: str = "INFO"):
    """Configure loguru logging with file and console output.

    Args:
        log_dir: directory for log files
        level: logging level
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"agenttextgan_{timestamp}.log"

    logger.add(
        str(log_file),
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{function}:{line} | {message}",
        rotation="50 MB",
        retention="7 days",
    )
    logger.info(f"Logging initialized: {log_file}")


def save_checkpoint(
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    gen_optimizer: torch.optim.Optimizer,
    disc_optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    checkpoint_dir: str = "checkpoints",
    filename: Optional[str] = None,
):
    """Save a training checkpoint.

    Args:
        generator: generator model
        discriminator: discriminator model
        gen_optimizer: generator optimizer
        disc_optimizer: discriminator optimizer
        epoch: current epoch
        step: current global step
        metrics: evaluation metrics dict
        checkpoint_dir: output directory
        filename: optional specific filename
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = f"checkpoint_epoch{epoch}_step{step}.pt"

    filepath = Path(checkpoint_dir) / filename
    metrics_json = _to_json_serializable(metrics)

    checkpoint = {
        "epoch": epoch,
        "step": step,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "gen_optimizer_state_dict": gen_optimizer.state_dict(),
        "disc_optimizer_state_dict": disc_optimizer.state_dict(),
        "metrics": metrics_json,
        "timestamp": datetime.now().isoformat(),
    }

    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved: {filepath}")

    # Also save metrics as JSON (human-readable)
    metrics_path = filepath.with_suffix(".json")
    with open(metrics_path, "w") as f:
        json.dump(
            {"epoch": epoch, "step": step, "metrics": metrics_json},
            f,
            indent=2,
        )


def load_checkpoint(
    filepath: str,
    generator: torch.nn.Module,
    discriminator: torch.nn.Module,
    gen_optimizer: Optional[torch.optim.Optimizer] = None,
    disc_optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a training checkpoint.

    Args:
        filepath: checkpoint file path
        generator: generator model
        discriminator: discriminator model
        gen_optimizer: generator optimizer (optional)
        disc_optimizer: discriminator optimizer (optional)
        device: target device

    Returns:
        checkpoint dict with epoch, step, metrics
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(filepath, map_location=device)

    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])

    if gen_optimizer and "gen_optimizer_state_dict" in checkpoint:
        gen_optimizer.load_state_dict(checkpoint["gen_optimizer_state_dict"])
    if disc_optimizer and "disc_optimizer_state_dict" in checkpoint:
        disc_optimizer.load_state_dict(checkpoint["disc_optimizer_state_dict"])

    logger.info(
        f"Checkpoint loaded: epoch={checkpoint['epoch']}, step={checkpoint['step']}"
    )

    return {
        "epoch": checkpoint["epoch"],
        "step": checkpoint["step"],
        "metrics": checkpoint.get("metrics", {}),
    }


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dict as a readable string.

    Args:
        metrics: dict of metric name → value

    Returns:
        formatted string
    """
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}: {v:.4f}")
        else:
            parts.append(f"{k}: {v}")
    return " | ".join(parts)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count trainable and total parameters in a model.

    Args:
        model: PyTorch model

    Returns:
        dict with 'total', 'trainable', 'frozen' counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }
