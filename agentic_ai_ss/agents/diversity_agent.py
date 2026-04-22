"""
AgentTextGAN — LLM Diversity Agent Module
===========================================
Implements three diversity scoring/paraphrasing strategies:

  1. LocalDiversityScorer  — BERTScore + Distinct-n, no API calls
  2. LLMDiversityAgent     — Full LLM API scoring + paraphrasing
  3. HybridDiversityAgent  — Local for training, LLM at checkpoints

Enhancement 2: Multi-scale diversity scoring
  • Token-level:    Distinct-1/2 ratios
  • Sentence-level: BERTScore pairwise cosine similarity
  • Semantic-level: Sentence-BERT embedding cluster spread

Reference: §3.3, §5.3, and Eq. 2 of the technical report.
"""

from __future__ import annotations

import re
import math
import torch
import numpy as np
from collections import Counter
from typing import List, Optional, Tuple
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import KMeans
except ImportError:
    silhouette_score = None
    KMeans = None


# ═══════════════════════════════════════════════════════════════════════
# 1. Local Diversity Scorer (no API calls)
# ═══════════════════════════════════════════════════════════════════════

class LocalDiversityScorer:
    """Computes diversity metrics locally using sentence embeddings.

    This is the primary scorer used during training to avoid
    expensive LLM API calls at every step.

    Diversity Score Computation (Eq. 2):
        S_div(B) = 1 - (2 / k(k-1)) * Σ_{i<j} sim(x_i, x_j)

    Multi-scale scoring (Enhancement 2):
        S_total = w_tok * D_token + w_sent * D_sentence + w_sem * D_semantic
    """

    def __init__(
        self,
        sentence_model_name: str = "all-MiniLM-L6-v2",
        use_multiscale: bool = True,
        token_weight: float = 0.3,
        sentence_weight: float = 0.4,
        semantic_weight: float = 0.3,
        device: Optional[str] = None,
    ):
        self.use_multiscale = use_multiscale
        self.token_weight = token_weight
        self.sentence_weight = sentence_weight
        self.semantic_weight = semantic_weight
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load sentence transformer for embedding-based similarity
        if SentenceTransformer is not None:
            self.sentence_model = SentenceTransformer(sentence_model_name)
            self.sentence_model.to(self.device)
            logger.info(f"Loaded sentence model: {sentence_model_name}")
        else:
            self.sentence_model = None
            logger.warning(
                "sentence-transformers not installed. "
                "Using token-level diversity only."
            )

    # ── Token-level diversity ──────────────────────────────────────
    @staticmethod
    def compute_distinct_n(texts: List[str], n: int = 2) -> float:
        """Compute Distinct-n: ratio of unique n-grams to total n-grams.

        Args:
            texts: list of generated texts
            n: n-gram order (1 for unigrams, 2 for bigrams)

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

        unique_ngrams = set(all_ngrams)
        return len(unique_ngrams) / len(all_ngrams)

    def compute_token_diversity(self, texts: List[str]) -> float:
        """Average of Distinct-1 and Distinct-2."""
        d1 = self.compute_distinct_n(texts, n=1)
        d2 = self.compute_distinct_n(texts, n=2)
        return (d1 + d2) / 2.0

    # ── Sentence-level diversity (BERTScore pairwise) ──────────────
    def compute_sentence_diversity(self, texts: List[str]) -> float:
        """Compute pairwise cosine diversity using sentence embeddings.

        S_div = 1 - (2 / k(k-1)) * Σ_{i<j} cos_sim(e_i, e_j)
        """
        if self.sentence_model is None or len(texts) < 2:
            return 0.5  # neutral fallback

        embeddings = self.sentence_model.encode(
            texts, convert_to_tensor=True, show_progress_bar=False
        )

        # Normalize embeddings
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        # Compute pairwise cosine similarity matrix
        sim_matrix = torch.mm(embeddings, embeddings.t())  # [k, k]

        k = len(texts)
        if k < 2:
            return 0.5

        # Extract upper triangle (excluding diagonal)
        mask = torch.triu(torch.ones(k, k, device=sim_matrix.device), diagonal=1)
        pairwise_sum = (sim_matrix * mask).sum()
        num_pairs = k * (k - 1) / 2

        avg_similarity = pairwise_sum / num_pairs
        diversity = 1.0 - avg_similarity.item()

        return max(0.0, min(1.0, diversity))

    # ── Semantic-level diversity (cluster spread) ──────────────────
    def compute_semantic_diversity(self, texts: List[str]) -> float:
        """Compute semantic diversity using embedding cluster spread.

        Uses silhouette score of K-means clustering to estimate
        how spread the generated texts are in semantic space.
        """
        if (
            self.sentence_model is None
            or silhouette_score is None
            or len(texts) < 4
        ):
            return 0.5  # neutral fallback

        embeddings = self.sentence_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )

        # Determine number of clusters (heuristic: sqrt(n), min 2)
        n_clusters = max(2, min(int(math.sqrt(len(texts))), len(texts) // 2))

        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
            labels = kmeans.fit_predict(embeddings)
            score = silhouette_score(embeddings, labels)
            # Normalize to [0, 1]: silhouette in [-1, 1]
            diversity = (score + 1) / 2.0
        except Exception:
            diversity = 0.5

        return diversity

    # ── Combined diversity score ───────────────────────────────────
    def score_diversity(self, texts: List[str]) -> float:
        """Compute the overall diversity score for a batch.

        If multiscale is enabled:
            S = w_tok * D_tok + w_sent * D_sent + w_sem * D_sem

        Otherwise: uses sentence-level pairwise diversity only (Eq. 2).

        Args:
            texts: list of generated text strings

        Returns:
            diversity score in [0, 1]
        """
        if len(texts) < 2:
            return 0.0

        if self.use_multiscale:
            d_token = self.compute_token_diversity(texts)
            d_sentence = self.compute_sentence_diversity(texts)
            d_semantic = self.compute_semantic_diversity(texts)

            score = (
                self.token_weight * d_token
                + self.sentence_weight * d_sentence
                + self.semantic_weight * d_semantic
            )
            return score
        else:
            return self.compute_sentence_diversity(texts)

    def get_detailed_scores(self, texts: List[str]) -> dict:
        """Return all diversity sub-scores for logging."""
        return {
            "token_diversity": self.compute_token_diversity(texts),
            "sentence_diversity": self.compute_sentence_diversity(texts),
            "semantic_diversity": self.compute_semantic_diversity(texts),
            "distinct_1": self.compute_distinct_n(texts, n=1),
            "distinct_2": self.compute_distinct_n(texts, n=2),
            "overall": self.score_diversity(texts),
        }


# ═══════════════════════════════════════════════════════════════════════
# 2. LLM Diversity Agent (API-based)
# ═══════════════════════════════════════════════════════════════════════

class LLMDiversityAgent:
    """Uses an LLM API to score diversity and paraphrase texts.

    This agent provides high-quality scoring but is expensive;
    intended for validation checkpoints or hybrid mode.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        max_tokens: int = 200,
        temperature: float = 0.7,
    ):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = None

        self._init_client(api_key)

    def _init_client(self, api_key: Optional[str] = None):
        """Initialize the LLM API client."""
        try:
            if self.provider == "openai":
                import openai
                self.client = openai.OpenAI(api_key=api_key)
            elif self.provider == "anthropic":
                import anthropic
                self.client = anthropic.Anthropic(api_key=api_key)
            else:
                logger.warning(f"Unknown provider: {self.provider}. LLM agent disabled.")
        except Exception as e:
            logger.warning(f"Failed to init LLM client: {e}. Agent will use fallback.")
            self.client = None

    def score_diversity(self, texts: List[str]) -> float:
        """Score diversity using LLM evaluation.

        Args:
            texts: list of generated texts

        Returns:
            diversity score in [0.0, 1.0]
        """
        if self.client is None:
            logger.warning("LLM client not initialized. Returning fallback.")
            return 0.5

        prompt = (
            f"You are a text diversity evaluator for biomedical text generation. "
            f"Rate the lexical and semantic diversity of the following {len(texts)} "
            f"texts on a scale of 0.0 (identical/repetitive) to 1.0 (maximally diverse). "
            f"Consider vocabulary variety, sentence structure, and semantic coverage.\n\n"
            f"Output ONLY a single float number.\n\n"
            f"Texts:\n"
            + "\n".join([f"{i+1}. {t[:200]}" for i, t in enumerate(texts)])
            + "\n\nDiversity score:"
        )

        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=10,
                    temperature=0.0,
                    messages=[{"role": "user", "content": prompt}],
                )
                score_str = response.choices[0].message.content.strip()
            elif self.provider == "anthropic":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=10,
                    messages=[{"role": "user", "content": prompt}],
                )
                score_str = response.content[0].text.strip()
            else:
                return 0.5

            # Parse float from response
            match = re.search(r"(\d+\.?\d*)", score_str)
            if match:
                score = float(match.group(1))
                return max(0.0, min(1.0, score))
            return 0.5

        except Exception as e:
            logger.error(f"LLM scoring failed: {e}")
            return 0.5

    def paraphrase(self, text: str) -> str:
        """Paraphrase a biomedical text using LLM.

        Args:
            text: input text to paraphrase

        Returns:
            paraphrased text string
        """
        if self.client is None:
            return text  # fallback: return original

        prompt = (
            "Paraphrase the following biomedical text. "
            "Preserve all factual content and medical terminology, "
            "but change the wording, sentence structure, and phrasing "
            "significantly to increase diversity.\n\n"
            f"Text: {text[:500]}\n\n"
            "Paraphrase:"
        )

        try:
            if self.provider == "openai":
                response = self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content.strip()
            elif self.provider == "anthropic":
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text.strip()
            else:
                return text

        except Exception as e:
            logger.error(f"LLM paraphrasing failed: {e}")
            return text

    def paraphrase_batch(self, texts: List[str]) -> List[str]:
        """Paraphrase a batch of texts."""
        return [self.paraphrase(t) for t in texts]


# ═══════════════════════════════════════════════════════════════════════
# 3. Hybrid Diversity Agent
# ═══════════════════════════════════════════════════════════════════════

class HybridDiversityAgent:
    """Combines local and LLM-based scoring.

    Uses local scorer during training for speed, and full LLM scorer
    at validation checkpoints for accurate diversity measurement.

    Also wraps the paraphraser for periodic injection.
    """

    def __init__(
        self,
        local_scorer: Optional[LocalDiversityScorer] = None,
        llm_agent: Optional[LLMDiversityAgent] = None,
        scoring_mode: str = "local",
    ):
        self.local_scorer = local_scorer or LocalDiversityScorer()
        self.llm_agent = llm_agent
        self.scoring_mode = scoring_mode

    def score_diversity(
        self,
        texts: List[str],
        use_llm: bool = False,
    ) -> float:
        """Score diversity using configured mode.

        Args:
            texts: list of generated texts
            use_llm: force LLM scoring (for validation)

        Returns:
            diversity score in [0, 1]
        """
        if use_llm and self.llm_agent is not None:
            return self.llm_agent.score_diversity(texts)
        return self.local_scorer.score_diversity(texts)

    def get_detailed_scores(self, texts: List[str]) -> dict:
        """Return detailed diversity breakdown."""
        return self.local_scorer.get_detailed_scores(texts)

    def paraphrase(self, text: str) -> str:
        """Paraphrase a text using LLM agent.

        Falls back to simple word-level augmentation if LLM unavailable.
        """
        if self.llm_agent is not None:
            return self.llm_agent.paraphrase(text)
        return self._simple_paraphrase(text)

    def paraphrase_batch(self, texts: List[str]) -> List[str]:
        """Paraphrase a batch of texts."""
        return [self.paraphrase(t) for t in texts]

    @staticmethod
    def _simple_paraphrase(text: str) -> str:
        """Very basic word-order shuffling as a no-API fallback.

        This is a minimal fallback — real paraphrasing requires an LLM.
        We shuffle clause-level chunks to provide some variation.
        """
        sentences = text.split(". ")
        if len(sentences) > 1:
            import random
            random.shuffle(sentences)
        return ". ".join(sentences)
