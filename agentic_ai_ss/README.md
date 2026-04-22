# AgentTextGAN 🧬

## Agent-Controlled GAN for Text Diversity Enhancement

> Using LLM as Diversity Scorer & Paraphraser with PubMed Abstracts & MIMIC-III Clinical Notes

---

## 🎯 Overview

**AgentTextGAN** is a novel framework that addresses the core limitations of existing text GANs — **mode collapse** and **semantic homogeneity** — by integrating an LLM agent as both a **diversity scorer** and **paraphraser**. The system is evaluated on biomedical text from PubMed abstracts and MIMIC-III clinical notes.

### Key Innovation

The LLM acts as an **intelligent agent** rather than a static module:
- 📊 **Scores** generated text batches for lexical and semantic diversity
- ✍️ **Paraphrases** outputs to encourage variation
- ⚡ **Provides reward signals** back to the GAN generator at training time

---

## 🏗️ Architecture

```
┌────────────┐     ┌──────────────┐     ┌────────────┐     ┌─────────────┐
│  Noise     │────▶│ Generator    │────▶│ Fake Text  │     │ Real Text   │
│  z ~ N(0,I)│     │ G_θ (GPT-2) │     │  x̂         │     │ (PubMed/    │
└────────────┘     └──────────────┘     └─────┬──────┘     │  MIMIC-III) │
                         ▲                    │             └──────┬──────┘
                         │                    ▼                    │
                   ┌─────┴──────┐     ┌──────────────┐           │
                   │ ∇_θ L_total│     │ LLM Agent A  │           │
                   └─────┬──────┘     │ (Mistral-7B) │           │
                         │            └──┬───────┬───┘           │
                         │               │       │               │
                   ┌─────┴──────┐  ┌─────┴──┐ ┌──┴────────┐     │
                   │  Update    │  │Diversity│ │Paraphraser│     │
                   │  Generator │  │ Scorer  │ │           │     │
                   └─────┬──────┘  └─────┬───┘ └────┬──────┘     │
                         │               │          │             │
                   ┌─────┴──────────────┴──────────┴─────────────┴───┐
                   │              Reward Module R                     │
                   │  L_total = L_GAN + λ·S_div(B) + β·L_aug        │
                   └─────────────────────────────────────────────────┘
```

---

## 📦 Project Structure

```
sai/
├── app.py                    # Streamlit interactive UI
├── main.py                   # CLI entry point
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── config/
│   ├── __init__.py
│   └── config.py             # All hyperparameters & presets
├── models/
│   ├── __init__.py
│   ├── generator.py          # GPT-2 based generator
│   ├── discriminator.py      # BERT-based discriminator
│   └── agent_textgan.py      # Full system orchestration
├── agents/
│   ├── __init__.py
│   └── diversity_agent.py    # LLM diversity scorer + paraphraser
├── data/
│   ├── __init__.py
│   └── dataset.py            # PubMed & MIMIC-III data loading
├── training/
│   ├── __init__.py
│   ├── trainer.py            # Training loop (Algorithm 1)
│   └── losses.py             # Custom loss functions
├── evaluation/
│   ├── __init__.py
│   └── metrics.py            # BLEU, Self-BLEU, BERTScore, etc.
└── utils/
    ├── __init__.py
    └── helpers.py             # Utilities (seed, logging, checkpoints)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Streamlit App

```bash
streamlit run app.py
```

### 3. CLI Training

```bash
# Demo mode (lightweight, CPU-friendly)
python main.py --mode demo

# Full training on PubMed
python main.py --mode train --dataset pubmed --config demo --epochs 5

# Generate samples
python main.py --mode generate --num_samples 10 --prompt "The study investigates"
```

---

## 📐 Mathematical Formulation

### Standard Adversarial Objective (Eq. 1)
$$\mathcal{L}_{GAN} = \mathbb{E}_{x \sim p_{data}}[\log D_\phi(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D_\phi(G_\theta(z)))]$$

### LLM Diversity Score (Eq. 2)
$$\mathcal{S}_{div}(\mathcal{B}) = 1 - \frac{2}{k(k-1)} \sum_{i < j} \text{sim}(\hat{x}_i, \hat{x}_j)$$

### Diversity-Augmented Generator Loss (Eq. 3)
$$\mathcal{L}_G = -\mathbb{E}_{z}[\log D_\phi(G_\theta(z))] - \lambda \cdot \mathcal{S}_{div}(\mathcal{B})$$

### Full Objective (Eq. 5)
$$\boxed{\mathcal{L}_{total} = \mathcal{L}_{GAN} + \lambda \cdot \mathcal{S}_{div}(\mathcal{B}) + \beta \cdot \mathcal{L}_{aug}}$$

---

## 🔬 Research Enhancements

| Enhancement | Description |
|---|---|
| **λ-Cosine Annealing** | Diversity weight ramps up gradually via cosine schedule |
| **Multi-Scale Diversity** | Token + Sentence + Semantic level scoring |
| **Spectral Normalization** | Stabilizes discriminator training |
| **Replay Buffer** | Stores high-diversity samples to prevent forgetting |
| **Lightweight Local Scorer** | BERTScore-based scoring without API calls |

---

## 📊 Expected Results (PubMed)

| Model | BLEU-4 ↑ | Self-BLEU ↓ | BERTScore ↑ | Distinct-2 ↑ | PPL ↓ |
|---|---|---|---|---|---|
| TextGAN | 0.18 | 0.72 | 0.71 | 0.43 | 89.3 |
| RelGAN | 0.21 | 0.68 | 0.73 | 0.47 | 84.1 |
| GPT-2 (no GAN) | 0.24 | 0.65 | 0.76 | 0.51 | 71.2 |
| **AgentTextGAN** | **0.26** | **0.51** | **0.79** | **0.63** | **68.7** |

---

## 📚 Datasets

- **PubMed Abstracts**: [Kaggle](https://www.kaggle.com/datasets/owaiskhan9654/pubmed-multilabel-text-classification) — ~200K biomedical abstracts
- **MIMIC-III**: [PhysioNet](https://physionet.org/content/mimiciii/) — ~2M clinical notes (requires IRB)

---

## 📖 References

1. Yu et al. (2017). SeqGAN. *AAAI*.
2. Zhang et al. (2017). TextGAN. *ICML*.
3. Nie et al. (2019). RelGAN. *ICLR*.
4. Keskar et al. (2019). CTRL. *arXiv*.
5. Anaby-Tavor et al. (2020). Data augmentation with GPT-2. *AAAI*.
6. Zhang et al. (2020). BERTScore. *ICLR*.
7. Johnson et al. (2016). MIMIC-III. *Scientific Data*.

---

## 📄 License

This project is developed for academic and research purposes.

---

*AgentTextGAN v1.0 — 2025*
