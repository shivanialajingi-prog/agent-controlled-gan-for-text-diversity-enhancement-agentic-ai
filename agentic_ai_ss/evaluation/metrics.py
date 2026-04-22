"""
AgentTextGAN — Evaluation Metrics
===================================
Comprehensive evaluation suite for text generation quality and diversity:

  1. BLEU-4          — N-gram overlap with references (quality)
  2. Self-BLEU       — BLEU among generated texts (diversity, lower=better)
  3. BERTScore       — Semantic similarity to references (quality)
  4. Distinct-1/2    — Unique n-gram ratios (diversity)
  5. Perplexity      — Language model perplexity (fluency)
  6. FID (text)      — Fréchet distance in embedding space (overall)

Reference: §6 of the technical report.
"""

from __future__ import annotations

import math
import logging
import numpy as np
from collections import Counter
from typing import List, Dict, Optional, Tuple

try:
    import torch
except ImportError:
    torch = None

try:
    from loguru import logger
except ImportError:
    logger = logging.getLogger(__name__)

try:
    from nltk.translate.bleu_score import (
        sentence_bleu,
        SmoothingFunction,
        corpus_bleu,
    )
    import nltk
    # Ensure punkt tokenizer is available
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
except ImportError:
    sentence_bleu = None
    corpus_bleu = None
    logger.warning("nltk not installed. BLEU metrics unavailable.")

try:
    from bert_score import score as bert_score_compute
except ImportError:
    bert_score_compute = None
    logger.warning("bert-score not installed. BERTScore unavailable.")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from scipy.linalg import sqrtm
except ImportError:
    sqrtm = None


# ═══════════════════════════════════════════════════════════════════════
# 1. BLEU Score
# ═══════════════════════════════════════════════════════════════════════

def compute_bleu(
    generated: List[str],
    references: List[str],
    max_order: int = 4,
) -> Dict[str, float]:
    """Compute BLEU-1 through BLEU-n between generated and reference texts.

    Args:
        generated: list of generated text strings
        references: list of reference text strings
        max_order: maximum n-gram order

    Returns:
        dict with bleu-1 through bleu-n scores
    """
    if sentence_bleu is None:
        return {f"bleu_{i}": 0.0 for i in range(1, max_order + 1)}

    smoother = SmoothingFunction().method1
    scores = {f"bleu_{i}": [] for i in range(1, max_order + 1)}

    for gen_text in generated:
        gen_tokens = gen_text.lower().split()
        ref_tokens_list = [r.lower().split() for r in references]

        for n in range(1, max_order + 1):
            weights = [1.0 / n] * n + [0.0] * (max_order - n)
            try:
                score = sentence_bleu(
                    ref_tokens_list,
                    gen_tokens,
                    weights=weights[:max_order],
                    smoothing_function=smoother,
                )
                scores[f"bleu_{n}"].append(score)
            except Exception:
                scores[f"bleu_{n}"].append(0.0)

    return {k: np.mean(v) if v else 0.0 for k, v in scores.items()}


# ═══════════════════════════════════════════════════════════════════════
# 2. Self-BLEU (Diversity — lower is better)
# ═══════════════════════════════════════════════════════════════════════

def compute_self_bleu(
    texts: List[str],
    max_order: int = 4,
    sample_size: Optional[int] = 200,
) -> float:
    """Compute Self-BLEU: average BLEU of each text against all others.

    Self-BLEU measures diversity: lower Self-BLEU = more diverse outputs.
    Defined in Texygen (Zhu et al., 2018).

    Args:
        texts: list of generated texts
        max_order: BLEU n-gram order
        sample_size: subsample size (for efficiency)

    Returns:
        Self-BLEU score (lower = more diverse)
    """
    if sentence_bleu is None or len(texts) < 2:
        return 0.0

    import random

    if sample_size and len(texts) > sample_size:
        texts = random.sample(texts, sample_size)

    smoother = SmoothingFunction().method1
    scores = []

    for i, hypothesis in enumerate(texts):
        hyp_tokens = hypothesis.lower().split()
        ref_tokens_list = [
            t.lower().split() for j, t in enumerate(texts) if j != i
        ]

        if not ref_tokens_list or not hyp_tokens:
            continue

        try:
            score = sentence_bleu(
                ref_tokens_list,
                hyp_tokens,
                smoothing_function=smoother,
            )
            scores.append(score)
        except Exception:
            pass

    return np.mean(scores) if scores else 0.0


# ═══════════════════════════════════════════════════════════════════════
# 3. BERTScore
# ═══════════════════════════════════════════════════════════════════════

def compute_bertscore(
    generated: List[str],
    references: List[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Compute BERTScore (precision, recall, F1) for generated vs reference.

    Args:
        generated: list of generated texts
        references: list of reference texts
        model_type: BERT model for scoring
        device: computation device

    Returns:
        dict with 'precision', 'recall', 'f1'
    """
    if bert_score_compute is None:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    if not device:
        device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"

    try:
        # Match lengths
        min_len = min(len(generated), len(references))
        P, R, F1 = bert_score_compute(
            generated[:min_len],
            references[:min_len],
            model_type=model_type,
            device=device,
            verbose=False,
        )
        return {
            "precision": P.mean().item(),
            "recall": R.mean().item(),
            "f1": F1.mean().item(),
        }
    except Exception as e:
        logger.error(f"BERTScore computation failed: {e}")
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}


# ═══════════════════════════════════════════════════════════════════════
# 4. Distinct-n
# ═══════════════════════════════════════════════════════════════════════

def compute_distinct_n(texts: List[str], n: int = 2) -> float:
    """Compute Distinct-n: ratio of unique n-grams to total n-grams.

    Higher = more lexically diverse.

    Args:
        texts: list of texts
        n: n-gram order

    Returns:
        distinct-n score in [0, 1]
    """
    all_ngrams = []
    for text in texts:
        tokens = text.lower().split()
        ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
        all_ngrams.extend(ngrams)

    if not all_ngrams:
        return 0.0

    return len(set(all_ngrams)) / len(all_ngrams)


# ═══════════════════════════════════════════════════════════════════════
# 5. Perplexity
# ═══════════════════════════════════════════════════════════════════════

def compute_perplexity(
    texts: List[str],
    model_name: str = "gpt2",
    device: Optional[str] = None,
    max_length: int = 128,
) -> float:
    """Compute GPT-2 perplexity for generated texts.

    Lower perplexity = more fluent / natural text.

    Args:
        texts: list of generated texts
        model_name: language model for PPL computation
        device: computation device
        max_length: max sequence length

    Returns:
        mean perplexity across texts
    """
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    if torch is None:
        logger.warning("torch not installed. Perplexity unavailable.")
        return float("inf")

    if not device:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        tokenizer = GPT2Tokenizer.from_pretrained(model_name, padding_side="left")
        model = GPT2LMHeadModel.from_pretrained(model_name).to(device)
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        total_loss = 0.0
        count = 0

        for text in texts:
            if not text.strip():
                continue
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                total_loss += outputs.loss.item()
                count += 1

        if count == 0:
            return float("inf")

        avg_loss = total_loss / count
        perplexity = math.exp(avg_loss)
        return perplexity

    except Exception as e:
        logger.error(f"Perplexity computation failed: {e}")
        return float("inf")


# ═══════════════════════════════════════════════════════════════════════
# 6. Text FID (Fréchet Inception Distance in embedding space)
# ═══════════════════════════════════════════════════════════════════════

def compute_text_fid(
    generated: List[str],
    references: List[str],
    model_name: str = "all-MiniLM-L6-v2",
) -> float:
    """Compute Fréchet distance between generated and reference embeddings.

    Uses sentence-transformer embeddings instead of Inception features.
    Lower FID = generated distribution closer to real.

    Args:
        generated: list of generated texts
        references: list of reference texts
        model_name: sentence transformer model

    Returns:
        FID score (lower = better)
    """
    if SentenceTransformer is None or sqrtm is None:
        return 0.0

    try:
        model = SentenceTransformer(model_name)

        gen_embeddings = model.encode(generated, show_progress_bar=False)
        ref_embeddings = model.encode(references, show_progress_bar=False)

        # Compute statistics
        mu_gen = np.mean(gen_embeddings, axis=0)
        sigma_gen = np.cov(gen_embeddings, rowvar=False)
        mu_ref = np.mean(ref_embeddings, axis=0)
        sigma_ref = np.cov(ref_embeddings, rowvar=False)

        # Compute FID
        diff = mu_gen - mu_ref
        covmean = sqrtm(sigma_gen @ sigma_ref)

        # Handle complex numbers from sqrtm
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = np.dot(diff, diff) + np.trace(sigma_gen + sigma_ref - 2 * covmean)
        return max(0.0, float(fid))

    except Exception as e:
        logger.error(f"FID computation failed: {e}")
        return 0.0


# ═══════════════════════════════════════════════════════════════════════
# 7. Evaluate All (convenience function)
# ═══════════════════════════════════════════════════════════════════════

def evaluate_all(
    generated: List[str],
    references: List[str],
    compute_ppl: bool = True,
    compute_fid_score: bool = False,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Run all evaluation metrics and return a summary dict.

    Args:
        generated: list of generated texts
        references: list of reference texts
        compute_ppl: whether to compute perplexity (slow)
        compute_fid_score: whether to compute FID (slow)
        device: computation device

    Returns:
        dict with all metric scores
    """
    results = {}

    logger.info("Computing BLEU scores...")
    bleu_scores = compute_bleu(generated, references)
    results.update(bleu_scores)

    logger.info("Computing Self-BLEU...")
    results["self_bleu"] = compute_self_bleu(generated)

    logger.info("Computing Distinct-n...")
    results["distinct_1"] = compute_distinct_n(generated, n=1)
    results["distinct_2"] = compute_distinct_n(generated, n=2)

    logger.info("Computing BERTScore...")
    bert_scores = compute_bertscore(generated, references, device=device)
    results["bertscore_f1"] = bert_scores["f1"]
    results["bertscore_precision"] = bert_scores["precision"]
    results["bertscore_recall"] = bert_scores["recall"]

    if compute_ppl:
        logger.info("Computing Perplexity...")
        results["perplexity"] = compute_perplexity(generated, device=device)

    if compute_fid_score:
        logger.info("Computing Text FID...")
        results["fid"] = compute_text_fid(generated, references)

    logger.info(f"Evaluation complete. Results: {results}")
    return results
