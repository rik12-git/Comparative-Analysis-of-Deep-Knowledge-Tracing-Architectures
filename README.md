# Comparative Analysis of Deep Knowledge Tracing Architectures

[![Study Project](https://img.shields.io/badge/Project-MATH%20F266%20Study%20Project-blue.svg)](file:///home/agnibh/Desktop/vscode/ML/kt/KT_Report.pdf)
[![Institution](https://img.shields.io/badge/Institution-BITS%20Pilani%2C%20Hyderabad%20Campus-orange.svg)](https://www.bits-pilani.ac.in/hyderabad/)
[![Framework](https://img.shields.io/badge/Toolkit-pyKT%20%7C%20PyTorch-ee4c2c.svg)](https://pykt-toolkit.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-ASSISTments2009-green.svg)](https://sites.google.com/site/assistmaborumentsdata/datasets/2009-2010-assistment)

> **A Project Report by:** Agnibh Karmakar (ID: `2024B4A70837H`)  
> **Supervisor:** Prof. PTV Praveen Kumar  
> **Course:** MATH F266: Study Project Course  
> **Department / Campus:** Birla Institute of Technology and Science Pilani (Rajasthan), Hyderabad Campus  
> **Official Document:** [KT_Report.pdf](file:///home/agnibh/Desktop/vscode/ML/kt/KT_Report.pdf) *(March 16, 2026)*

---

## Table of Contents
- [Executive Summary](#executive-summary)
- [1. Introduction & Motivation](#1-introduction--motivation)
- [2. Primary Model Architectures](#2-primary-model-architectures)
  - [2.1 DKT — Deep Knowledge Tracing](#21-dkt--deep-knowledge-tracing)
  - [2.2 DKT+ — Regularized Deep Knowledge Tracing](#22-dkt--regularized-deep-knowledge-tracing)
  - [2.3 DKVMN — Dynamic Key-Value Memory Networks](#23-dkvmn--dynamic-key-value-memory-networks)
  - [2.4 SAKT — Self-Attentive Knowledge Tracing](#24-sakt--self-attentive-knowledge-tracing)
  - [2.5 ATDKT — Enhancing DKT with Auxiliary Tasks](#25-atdkt--enhancing-dkt-with-auxiliary-tasks)
  - [2.6 KQN — Knowledge Query Network](#26-kqn--knowledge-query-network)
  - [2.7 Deep IRT — Deep Item Response Theory](#27-deep-irt--deep-item-response-theory)
  - [Architectural Comparison Matrix](#architectural-comparison-matrix)
- [3. Robustness Tests (Part 3)](#3-robustness-tests)
  - [3.1 Noise Injection Test](#31-noise-injection-test)
  - [3.2 Sequence Truncation Test](#32-sequence-truncation-test)
  - [3.3 Temporal Forgetting Test](#33-temporal-forgetting-test)
- [4. Educational Validity / Behavioral Tests (Part 4)](#4-educational-validity-tests)
  - [4.1 Perturbation Monotonicity Test](#41-perturbation-monotonicity-test)
  - [4.2 Knowledge State Continuity Test](#42-knowledge-state-continuity-test)
  - [4.3 Initial Knowledge State Test](#43-initial-knowledge-state-test)
  - [4.4 Convergence Stability Test](#44-convergence-stability-test)
  - [4.5 Summary of Educational Validity Tests](#45-summary-of-educational-validity-tests)
- [5. Inferences, Trade-offs & Conclusions (Part 5)](#5-inferences-trade-offs--conclusions)
  - [Core Architectural Trade-offs](#core-architectural-trade-offs)
  - [Model Strengths & Weaknesses](#model-strengths--weaknesses)
  - [Deployment Recommendation Matrix](#deployment-recommendation-matrix)
- [6. Codebase Architecture & Structure](#6-codebase-architecture--structure)
- [7. Setup & Execution Guide](#7-setup--execution-guide)
- [8. References & Citation Map](#8-references--citation-map)

---

## Executive Summary

Knowledge Tracing (KT) models a learner's evolving knowledge state from sequential interactions with educational exercises to forecast future performance. While modern deep learning KT models routinely attain high Area Under the ROC Curve (AUC), standard predictive metrics obscure critical failure modes under realistic learning conditions:

1. **Learning Non-Monotonicity**: Predicting decreased mastery after correct answers.
2. **Wild State Volatility**: Erratic jumps in knowledge state between consecutive steps.
3. **Absence of Difficulty Priors**: Inability to separate easy from hard concepts prior to interaction history.
4. **Saturation & Divergence**: Memory drift or failure to converge under repeated consistent evidence.
5. **Vulnerability to Noise & Breaks**: Catastrophic collapse in predictions under label flips or study session breaks.

This project delivers an empirical benchmark of **7 deep learning KT architectures** across two evaluation frameworks (**Robustness Tests** and **Educational Validity / Behavioral Tests**) using the benchmark **ASSISTments2009** dataset under 5-fold cross-validation in PyTorch (`pyKT` toolkit).

---

## 1. Introduction & Motivation

### 1.1 Mathematical Formulation
Let a student's interaction sequence be $X = \{x_1, x_2, \dots, x_T\}$, where each interaction $x_t = (q_t, c_t, r_t)$ consists of:
- $q_t$: Question attempted at step $t$,
- $c_t \in \{0, 1, \dots, C - 1\}$: Knowledge concept (skill) associated with the question ($C = 123$),
- $r_t \in \{0, 1\}$: Binary student response ($0 = \text{incorrect}, 1 = \text{correct}$).

The objective of the KT model is to estimate:
$$P(r_{t+1} = 1 \mid x_1, x_2, \dots, x_t, q_{t+1})$$

### 1.2 Dataset Specification: ASSISTments2009
All experiments use the official benchmark **ASSISTments2009** dataset:
| Property | Specification |
| :--- | :--- |
| **Total Questions** | 17,737 |
| **Total Knowledge Concepts (Skills)** | 123 |
| **Maximum Sequence Length** | 200 (padded) |
| **Cross-Validation Folds** | 5 folds (Folds 0–4) |
| **Evaluation Protocol** | Fold-based (Fold 0 held out for validation/testing, Folds 1–4 for training) |
| **Early Stopping** | Validation AUC patience = 10 epochs |
| **Inputs** | Questions, Knowledge Concepts, Binary Responses |

---

## 2. Primary Model Architectures

The benchmark evaluates 7 primary deep KT architectures covering recurrent, memory-augmented, and attention-based paradigms.

```
                    ┌─────────────────────────┐
                    │ Deep Knowledge Tracing  │
                    │      Architectures      │
                    └────────────┬────────────┘
         ┌───────────────────────┼──────────────────────┐
         │                       │                      │
   [LSTM-Based]            [Memory-Based]        [Attention-Based]
   ├── DKT                 ├── DKVMN             └── SAKT
   ├── DKT+                └── Deep IRT
   ├── ATDKT
   └── KQN
```

### 2.1 DKT — Deep Knowledge Tracing
*Reference: Piech et al., "Deep Knowledge Tracing", NeurIPS 2015 [1]*

DKT models student history as a temporal sequence processed by an LSTM. The interaction tuple $(c_t, r_t)$ is mapped into a single input embedding:
$$v_t = \text{Embedding}(c_t + C \cdot r_t) \in \mathbb{R}^d$$
where $2C = 246$ unique interaction representations exist. The latent knowledge representation evolves via:
$$h_t = \text{LSTM}(v_t, h_{t-1}) \in \mathbb{R}^d$$
The output vector $\hat{y}_t \in [0, 1]^C$ predicts mastery across all concepts simultaneously:
$$\hat{y}_t = \sigma(W_o h_t + b_o)$$
The specific target concept prediction is indexed: $P(r_{t+1}=1 \mid X_{1:t}, c_{t+1}) = \hat{y}_t[c_{t+1}]$.

| Parameter | Value |
| :--- | :--- |
| Embedding dimension ($d$) | 200 |
| LSTM hidden size | 200 |
| Dropout | 0.2 |
| Vocabulary size | 246 ($123 \times 2$) |
| Output dimension | 123 (full concept vector) |

---

### 2.2 DKT+ — Regularized Deep Knowledge Tracing
*Reference: Yeung & Yeung, "Addressing Two Problems in Deep Knowledge Tracing via Prediction-Consistent Regularization", L@S 2018 [2]*

DKT+ addresses two fundamental pathologies of DKT:
1. **Reconstruction Failure**: DKT predicting decreased mastery immediately after a correct response.
2. **Wavy Predictions**: High-frequency, erratic oscillations in mastery between consecutive steps.

DKT+ preserves the LSTM architecture of DKT but introduces three regularization penalties:
$$\mathcal{L}_{DKT+} = \mathcal{L}_{CE} + \lambda_r \cdot \mathcal{L}_r + \lambda_{w1} \cdot \mathcal{L}_{w1} + \lambda_{w2} \cdot \mathcal{L}_{w2}$$
- **Reconstruction Loss** $\mathcal{L}_r = \sum_t |\hat{y}_t[c_t] - r_t|$
- **Waviness L1 Loss** $\mathcal{L}_{w1} = \sum_t \|\hat{y}_{t+1} - \hat{y}_t\|_1$
- **Waviness L2 Loss** $\mathcal{L}_{w2} = \sum_t \|\hat{y}_{t+1} - \hat{y}_t\|_2^2$

| Parameter | Value |
| :--- | :--- |
| Architecture | Identical to DKT |
| $\lambda_r$ (reconstruction) | 0.01 |
| $\lambda_{w1}$ (waviness L1) | 0.003 |
| $\lambda_{w2}$ (waviness L2) | 3.0 |

---

### 2.3 DKVMN — Dynamic Key-Value Memory Networks
*Reference: Zhang et al., "Dynamic Key-Value Memory Networks for Knowledge Tracing", WWW 2017 [3]*

Replaces the monolithic recurrent state with an explicit external memory:
- **Key Matrix** $M^k \in \mathbb{R}^{N \times d_k}$ (static): Stores latent representations of knowledge concepts.
- **Value Matrix** $M_t^v \in \mathbb{R}^{N \times d_v}$ (dynamic): Tracks the student's mastery level across each memory slot.

Concept queries compute attention weights $w_t = \text{Softmax}(k_t^T M^k)$, read mastery $r_t = \sum_i w_{t, i} M_t^v(i)$, and update via erase and add gates:
$$M_{t+1}^v(i) = M_t^v(i) \odot (1 - w_{t,i} e_t) + w_{t,i} a_t$$

| Parameter | Value |
| :--- | :--- |
| Embedding dimension ($d$) | 200 |
| Memory slots ($N$) | 50 |
| Dropout | 0.2 |
| Output Type | Scalar prediction per step |

---

### 2.4 SAKT — Self-Attentive Knowledge Tracing
*Reference: Pandey & Karypis, "A Self-Attentive Model for Knowledge Tracing", EDM 2019 [4]*

Replaces recurrent transitions with multi-head self-attention. Past interaction embeddings serve as **keys** and **values**, while the query exercise serves as the **query**:
$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V$$
This enables the network to attend directly to relevant past interactions across arbitrary temporal distances without recurrence bottlenecks.

| Parameter | Value |
| :--- | :--- |
| Embedding dimension ($d$) | 256 |
| Attention heads ($H$) | 8 |
| Encoder blocks | 1 |
| Dropout | 0.2 |
| Sequence length (position embedding) | 200 |

---

### 2.5 ATDKT — Enhancing DKT with Auxiliary Tasks
*Reference: Liu et al., "Enhancing Deep Knowledge Tracing with Auxiliary Tasks", WWW 2023 [5]*

Augments DKT with auxiliary multi-task objectives during training:
1. **Question Tagging (QT)**: Predicts which knowledge concept an exercise belongs to ($l_1 = 0.5$).
2. **Individualized Prior Knowledge (IK)**: Predicts the student's historical correctness rate ($l_3 = 0.5$).

| Parameter | Value |
| :--- | :--- |
| Embedding dimension | 300 |
| LSTM hidden size | 300 |
| Dropout | 0.05 |
| QT loss weight ($l_1$) | 0.5 |
| IK loss weight ($l_3$) | 0.5 |
| IK prediction starts at step | 50 |
| Output MLP | Linear(300, 150) $\to$ ReLU $\to$ Dropout $\to$ Linear(150, 123) |

---

### 2.6 KQN — Knowledge Query Network
*Reference: Lee & Yeung, "Knowledge Query Network for Knowledge Tracing", LAK 2019 [6]*

Decomposes knowledge tracing into two independent vector representations:
1. **Knowledge Encoder**: An LSTM mapping the student's interaction history to a knowledge state vector $h_t \in \mathbb{R}^{d_h}$.
2. **Skill Encoder**: An MLP mapping the candidate concept into a skill requirement vector $e_c \in \mathbb{R}^{d_h}$.

Prediction is calculated via vector dot product alignment:
$$P(r_{t+1} = 1) = \sigma(h_t \cdot e_{c_{t+1}})$$

| Parameter | Value |
| :--- | :--- |
| Knowledge state dimension ($d_h$) | 128 |
| RNN hidden dimension | 128 |
| MLP hidden dimension | 128 |
| RNN layers | 1 (LSTM) |
| Dropout | 0.2 |

---

### 2.7 Deep IRT — Deep Item Response Theory
*Reference: Yeung, "Deep-IRT: Make Deep Learning Based Knowledge Tracing Explainable Using Item Response Theory", EDM 2019 [7]*

Integrates DKVMN with the classical 1-Parameter Logistic (1PL / Rasch) psychometric Item Response Theory model:
$$P(r_t = 1) = \sigma(a \cdot (\theta_t - \beta_j))$$
- $\theta_t \in \mathbb{R}$: Student ability dynamically extracted from memory reads: $\text{Linear}(200, 1) \to \text{Tanh}$.
- $\beta_j \in \mathbb{R}$: Concept difficulty statically extracted from concept embeddings: $\text{Linear}(200, 1) \to \text{Tanh}$.
- $a = 3.0$: Scaling factor.

| Parameter | Value |
| :--- | :--- |
| Embedding dimension | 200 |
| Memory slots ($N$) | 50 |
| Dropout | 0.2 |
| IRT scaling factor ($a$) | 3.0 |
| Ability layer / Difficulty layer | Linear(200, 1) $\to$ Tanh |

---

### Architectural Comparison Matrix

| Model | Year | Core Mechanism | Input Encoding | Output Type | Key Innovation |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **DKT** | 2015 | LSTM | Learned embedding | Full concept vector ($C$) | First deep learning approach to KT |
| **DKT+** | 2018 | LSTM + Regularization | Learned embedding | Full concept vector ($C$) | Waviness & reconstruction penalties |
| **DKVMN** | 2017 | Key-Value Memory | Key + Value embeddings | Scalar per step | External matrix memory with read/write |
| **SAKT** | 2019 | Transformer Attention | Interaction + Exercise emb | Scalar per step | Attention mechanism over past interactions |
| **ATDKT** | 2023 | LSTM + Auxiliary Tasks | Learned embedding | Full concept vector ($C$) | Multi-task learning (QT and IK objectives) |
| **KQN** | 2019 | LSTM + MLP dot product | One-hot / Learned | Scalar per step | Geometric student-skill vector alignment |
| **Deep IRT**| 2019 | Memory + Psychometrics | Key + Value embeddings | Scalar per step | Psychometric decomposition ($\theta_t - \beta_j$) |

---

## 3. Robustness Tests

Robustness tests evaluate performance degradation under controlled data corruption.

### 3.1 Noise Injection Test
Response labels in educational logs are flipped with probability $\alpha \in \{0, 0.05, 0.10, 0.20, 0.30\}$:
$$\tilde{r}_t = r_t \oplus \mathbf{1}[u_t < \alpha], \quad u_t \sim \text{Uniform}(0, 1)$$

#### Results Table:
| Model | $\text{AUC}(\alpha=0)$ | $\text{AUC}(\alpha=0.05)$ | $\text{AUC}(\alpha=0.10)$ | $\text{AUC}(\alpha=0.20)$ | $\text{AUC}(\alpha=0.30)$ | Robustness Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DKT+** | **0.834** | 0.777 | 0.727 | **0.643** | 0.572 | -0.863 |
| **DKT** | 0.832 | 0.776 | **0.729** | 0.636 | **0.573** | -0.865 |
| **ATDKT** | 0.833 | **0.779** | 0.724 | 0.635 | 0.567 | -0.887 |
| **KQN** | 0.830 | 0.773 | 0.719 | 0.637 | 0.567 | -0.867 |
| **DKVMN** | 0.827 | 0.769 | 0.717 | 0.627 | 0.569 | -0.861 |
| **Deep IRT** | 0.822 | 0.768 | 0.716 | 0.630 | 0.563 | -0.862 |
| **SAKT** | 0.757 | 0.717 | 0.687 | 0.619 | 0.563 | **-0.644** |
| *QDKT* | 0.706 | 0.678 | 0.651 | 0.607 | 0.564 | -0.469 |

> **Key Finding:** High-performing models exhibit remarkably consistent degradation slopes ($-0.86$ to $-0.89$), indicating that noise sensitivity is largely architecture-independent: a 10% label corruption costs approximately 8.6% in AUC.

---

### 3.2 Sequence Truncation Test
Evaluates cold-start performance and information saturation by evaluating models when sequences are truncated to the first $k \in \{5, 10, 20, 50, \text{Full}\}$ interactions.
- **Speed** ($k_1 \to k_2$): Per-step marginal improvement: $\frac{\text{AUC}(k_2) - \text{AUC}(k_1)}{k_2 - k_1}$
- **Saturation Gain** ($\text{SatGain}(k)$): Remaining AUC gap: $\text{AUC}(\text{Full}) - \text{AUC}(k)$

#### Results Table:
| Model | $\text{AUC}(k=5)$ | $\text{AUC}(k=10)$ | $\text{AUC}(k=20)$ | $\text{AUC}(k=50)$ | $\text{AUC}(\text{Full})$ | $\text{SatGain}(5)$ | $\text{Speed}(5 \to 10)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DKT+** | **0.815** | **0.820** | **0.822** | **0.829** | **0.834** | 0.019 | +0.0010 |
| **DKT** | 0.814 | 0.818 | 0.821 | 0.827 | 0.832 | 0.018 | +0.0009 |
| **ATDKT** | 0.813 | 0.818 | 0.821 | 0.828 | 0.833 | 0.020 | +0.0010 |
| **KQN** | 0.810 | 0.815 | 0.816 | 0.824 | 0.830 | 0.020 | +0.0009 |
| **DKVMN** | 0.808 | 0.812 | 0.815 | 0.822 | 0.827 | 0.019 | +0.0008 |
| **Deep IRT** | 0.805 | 0.810 | 0.812 | 0.818 | 0.822 | **0.016** | +0.0009 |
| **SAKT** | 0.788 | 0.785 | 0.780 | 0.768 | 0.757 | -0.031 | -0.0006 |
| *QDKT* | 0.674 | 0.672 | 0.678 | 0.687 | 0.706 | 0.032 | -0.0005 |

> **Key Finding:** Most architectures capture $97\text{--}98\%$ of their lifetime predictive accuracy within just the first 5 interactions ($\text{SatGain} \approx 0.02$). Deep IRT saturates fastest ($\text{SatGain} = 0.016$) owing to its explicit difficulty prior. SAKT exhibits negative speed as attention weights dilute over long histories.

---

### 3.3 Temporal Forgetting Test
Simulates inactivity breaks by inserting $g \in \{0, 5, 10, 20, 40, 80\}$ blank $(c=0, r=0)$ interactions prior to the final prediction target.
- **Drop** ($g$): $\text{AUC}(g=0) - \text{AUC}(g)$
- **Forgetting Sensitivity Slope** ($\text{FS Slope}$): Linear rate of decay $\frac{\Delta \text{AUC}}{\Delta g}$

#### Results Table:
| Model | $\text{AUC}(g=0)$ | $\text{AUC}(g=5)$ | $\text{AUC}(g=10)$ | $\text{AUC}(g=20)$ | $\text{AUC}(g=40)$ | $\text{AUC}(g=80)$ | FS Slope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DKT+** | **0.888** | 0.750 | 0.680 | 0.620 | 0.574 | 0.566 | -0.0031 |
| **DKT** | 0.880 | 0.728 | 0.655 | 0.598 | 0.577 | 0.578 | -0.0027 |
| **KQN** | 0.877 | 0.698 | 0.620 | 0.599 | 0.576 | 0.580 | -0.0024 |
| **ATDKT** | 0.876 | 0.693 | 0.619 | 0.594 | 0.592 | 0.588 | -0.0022 |
| **DKVMN** | 0.870 | **0.868** | **0.854** | **0.806** | **0.751** | 0.725 | -0.0020 |
| **Deep IRT**| 0.859 | 0.856 | 0.844 | 0.814 | 0.760 | 0.685 | -0.0023 |
| **SAKT** | 0.820 | 0.798 | 0.784 | 0.771 | 0.760 | **0.748** | **-0.0008** |

> **Key Finding:** LSTM-based models (DKT, DKT+, ATDKT, KQN) collapse catastrophically after a 5-step gap ($\Delta \text{AUC} = 13\text{--}19\%$) as blank inputs pull recurrent hidden states toward their origin attractor. In contrast, Memory models (DKVMN, Deep IRT) drop by merely $0.25\text{--}0.30\%$ because unaddressed memory slots remain intact. SAKT achieves the shallowest decay slope ($-0.0008$).

---

## 4. Educational Validity / Behavioral Tests

Inspired by Kim et al. (*EDM 2023* [8]), these tests assess whether model reasoning conforms to pedagogical principles.

### 4.1 Perturbation Monotonicity Test
Applies three atomic edits at sequence midpoint $m = \lfloor T/2 \rfloor$:
- **Insertion**: Inserting a correct response $(c_m, 1) \implies$ future predictions should increase.
- **Deletion**: Removing $(c_m, r_m) \implies$ predictions decrease if $r_m = 1$, increase if $r_m = 0$.
- **Flip**: Inverting $r_m \to 1 - r_m \implies$ predictions decrease if flipped $1 \to 0$.

#### Results Table:
| Model | Insertion Pass (%) | Deletion Pass (%) | Flip Pass (%) | Average Pass (%) |
| :--- | :---: | :---: | :---: | :---: |
| **KQN** | **83.8%** | **82.5%** | **88.2%** | **84.8%** |
| **Deep IRT** | 78.9% | 77.1% | 85.0% | 80.3% |
| **DKVMN** | 80.0% | 76.4% | 83.8% | 80.1% |
| **DKT+** | 75.0% | 74.3% | 78.3% | 75.9% |
| **DKT** | 74.3% | 71.6% | 76.3% | 74.1% |
| **ATDKT** | 72.8% | 69.3% | 77.8% | 73.3% |
| **SAKT** | 57.4% | 57.2% | 87.8% | 67.5% |

> **Key Finding:** KQN demonstrates the highest monotonicity ($84.8\%$). SAKT exhibits a sharp dichotomy: near-random on insertion/deletion ($57\%$) due to index shifts in positional encodings, but robust on flip ($87.8\%$).

---

### 4.2 Knowledge State Continuity Test
Evaluates whether student knowledge state ($KS_t$) evolves smoothly without wild, erratic jumps:
$$\Delta KS = \frac{1}{|U|} \sum_{u \in U} \frac{1}{T_u - 1} \sum_{t=1}^{T_u - 1} |KS_{t+1}^{(u)} - KS_t^{(u)}|$$

#### Results Table:
| Model | Avg Step $\Delta$ (%) | Max Step $\Delta$ (%) | Continuity Evaluation |
| :--- | :---: | :---: | :--- |
| **Deep IRT** | **0.61%** | 8.07% | Ideal (smooth per-step, broad total range) |
| **DKVMN** | 0.68% | 8.79% | Ideal (gradual updates across memory slots) |
| **DKT+** | 0.91% | **3.77%** | Smooth but overly rigid (waviness penalized) |
| **DKT** | 1.05% | 4.03% | Smooth but rigid |
| **SAKT** | 1.94% | 16.36% | Moderate volatility |
| **ATDKT** | 2.39% | 9.20% | Moderate volatility |
| **KQN** | 12.90% | 49.90% | **Severe Discontinuity** (jumpy angular boundaries) |

![Knowledge State Continuity Plot](results/plots/continuity_manhattan.png)

---

### 4.3 Initial Knowledge State Test
Evaluates whether zero-history model predictions correlate with empirical concept difficulty $CR_j$:
$$CR_j = \frac{\sum_{u,t} \mathbf{1}[c_t^{(u)} = j \wedge r_t^{(u)} = 1]}{\sum_{u,t} \mathbf{1}[c_t^{(u)} = j]}$$

#### Results Table:
| Model | Spearman $\rho$ (%) | Pearson $r$ (%) | $p$-value |
| :--- | :---: | :---: | :---: |
| **Deep IRT** | **82.6%** | **80.4%** | $3.3 \times 10^{-31}$ |
| **DKVMN** | 76.6% | 76.0% | $2.1 \times 10^{-24}$ |
| **SAKT** | 69.6% | 68.2% | $1.2 \times 10^{-18}$ |
| **ATDKT** | 67.9% | 70.5% | $1.5 \times 10^{-17}$ |
| **KQN** | 60.7% | 60.8% | $2.0 \times 10^{-13}$ |
| **DKT+** | 59.0% | 51.5% | $1.3 \times 10^{-12}$ |
| **DKT** | 52.6% | 45.3% | $6.7 \times 10^{-10}$ |

![Initial Knowledge State Scatter](results/plots/initial_ks_scatter.png)

> **Key Finding:** Deep IRT achieves the highest rank correlation ($\rho = 82.6\%$) because difficulty $\beta_j = \tanh(W_\beta k_j)$ is architecturally disentangled. Vanilla recurrent models (DKT/DKT+) have weak concept difficulty awareness ($\rho \approx 53\text{--}59\%$).

---

### 4.4 Convergence Stability Test
Edge-case evaluation with virtual sequences of 50 repeated all-correct $(j, 1)$ or all-incorrect $(j, 0)$ interactions across the top 50 concepts:
$$\text{Trend} = \text{AUC}@50 - \text{AUC}@5$$

#### Results Table:
| Model | AUC@5 | AUC@10 | AUC@50 | Trend Classification |
| :--- | :---: | :---: | :---: | :--- |
| **DKT+** | **0.980** | **0.980** | 0.979 | **Stable** (consistent, well-calibrated) |
| **DKT** | 0.976 | 0.977 | 0.976 | **Stable** |
| **KQN** | 0.963 | 0.970 | **0.990** | **Improving** (highest long-term separation) |
| **SAKT** | 0.936 | 0.939 | 0.947 | **Improving** |
| **ATDKT** | 0.966 | 0.959 | 0.955 | Slight decline |
| **Deep IRT** | 0.933 | 0.903 | 0.800 | **Degrading** (memory saturation) |
| **DKVMN** | 0.924 | 0.898 | 0.818 | **Degrading** (memory saturation) |

![Convergence Test Trajectory](results/plots/convergence_plot.png)

> **Key Finding:** DKT+ is the most stable converger ($0.980$, flat trend). KQN reaches the highest asymptotic separation ($0.990$). DKVMN and Deep IRT degrade under repeated writes as memory values saturate and drift ($0.924 \to 0.818$).

---

### 4.5 Summary of Educational Validity Tests

| Test | Pedagogical Property | Input Tested | Primary Metric | What 100% Signifies |
| :--- | :--- | :--- | :--- | :--- |
| **Perturbation** | Monotonicity | Perturbed sequences | Pass Rate (%) | Predictions always shift in the logical direction |
| **Continuity** | Smoothness | Real student logs | $\Delta KS$ (%) | Knowledge state evolves with minimal volatility |
| **Initial KS** | Difficulty awareness | Zero-history queries | Spearman $\rho$ (%) | Perfect correlation with global concept difficulty |
| **Convergence** | Evidence accumulation | Repeated sequences ($n=50$) | AUC@$s$ | Complete discrimination between mastery & non-mastery |

---

## 5. Inferences, Trade-offs & Conclusions

### Core Architectural Trade-offs

1. **Monotonicity vs. Continuity**: High responsiveness to individual interactions often causes erratic state volatility. KQN achieves the highest monotonicity ($85\%$) but is severely jumpy ($\Delta KS = 12.9\%$, $\max = 49.9\%$). DKT+ achieves smooth continuity ($0.91\%$) at the cost of lower monotonicity ($76\%$).
2. **Gap Resilience vs. Convergence Stability**: Memory networks (DKVMN, Deep IRT) persist through session breaks (drop $< 0.3\%$) but suffer from memory drift and saturation on repeated inputs ($\text{AUC}@50 \approx 0.81$). LSTMs converge reliably ($\text{AUC}@50 \approx 0.98$) but collapse under inactivity gaps ($\text{Drop} \approx 15\%$).
3. **Accuracy vs. Robustness**: Higher-performing models ($\text{AUC} \approx 0.83$) show steeper degradation slopes under noise ($-0.86$ to $-0.89$) than lower-baseline models.

### Model Strengths & Weaknesses

| Model | Primary Strengths | Critical Weaknesses |
| :--- | :--- | :--- |
| **DKT** | Stable convergence, robust noise curve | Weak difficulty awareness ($\rho = 53\%$), gap-fragile |
| **DKT+** | Most stable convergence, smooth LSTM trajectory | Weak difficulty awareness ($\rho = 59\%$), gap-fragile |
| **DKVMN** | Highly gap-resilient, strong difficulty awareness | Memory saturation under repeated identical inputs |
| **SAKT** | Most gap-robust ($\text{FS Slope} = -0.0008$) | Position-fragile (insertion/deletion pass rate $= 57\%$) |
| **ATDKT** | Balanced performance, high accuracy | Steep noise slope ($-0.89$), gap-fragile |
| **KQN** | Highest monotonicity ($85\%$), top AUC@50 ($0.990$) | Extreme discontinuity ($\max \Delta KS = 49.9\%$) |
| **Deep IRT**| Highest difficulty awareness ($\rho = 83\%$), smoothest | Memory saturation under repeated inputs |

### Deployment Recommendation Matrix

| Deployment Priority | Recommended Architecture | Operational Rationale |
| :--- | :---: | :--- |
| **Production Reliability** | **DKT+** | Most stable across all tests; no catastrophic edge-case failures |
| **Interpretability & Cold-Start** | **Deep IRT** | Explicit ability ($\theta$) and difficulty ($\beta$) psychometric variables |
| **Sensitivity to Individual Learning**| **KQN** | Highest monotonicity; reacts immediately to student responses |
| **Irregular / Intermittent Usage** | **DKVMN / SAKT** | High persistence through extended breaks between learning sessions |

---

## 6. Codebase Architecture & Structure

```text
/home/agnibh/Desktop/vscode/ML/kt/
├── README.md                      # Complete academic project documentation
├── KT_Report.pdf                  # Official study project report (Agnibh Karmakar)
├── requirements.txt               # Project dependencies
├── run_evaluations.py             # Unified evaluation CLI runner
├── .gitignore                     # Git ignore rules
│
├── pykt/                          # Core Knowledge Tracing library engine
│   ├── models/                    # DKT, DKT+, DKVMN, SAKT, ATDKT, KQN, Deep IRT
│   ├── datasets/                  # Dataloaders, sequence builders, fold splitters
│   ├── preprocess/                # Data cleaning and tokenization
│   └── utils/                     # Utility metrics and logging
│
├── configs/                       # pyKT configuration files
│   └── data_config.json           # ASSISTments2009 dataset configuration
│
├── evaluations/                   # Benchmarking & behavioral testing suites
│   ├── robustness/
│   │   ├── noise_test.py          # Part 3.1: Label noise injection
│   │   ├── truncation_test.py     # Part 3.2: Sequence truncation
│   │   └── forgetting_test.py     # Part 3.3: Inactivity gap forgetting
│   └── behavioral/
│       ├── run_behavioral_tests.py # Master runner for behavioral testing suite
│       ├── behavioral_test_utils.py# Model discovery & sequence inference helpers
│       ├── perturbation_test.py   # Part 4.1: Monotonicity testing
│       ├── continuity_test.py     # Part 4.2: KS continuity testing
│       ├── initial_ks_test.py     # Part 4.3: Initial difficulty awareness testing
│       └── convergence_test.py    # Part 4.4: Convergence testing
│
├── results/                       # Generated benchmark results
│   ├── robustness/                # CSV outputs for noise, truncation, forgetting
│   ├── behavioral/                # CSV outputs for perturbation, continuity, etc.
│   └── plots/                     # Figures from KT_Report.pdf (PNG format)
│
├── saved_models/                  # Trained model checkpoints on ASSIST2009 (Fold 0)
│   ├── assist2009_dkt/
│   ├── assist2009_dkt+/
│   ├── assist2009_dkvmn/
│   ├── assist2009_sakt/
│   ├── assist2009_atdkt/
│   ├── assist2009_kqn/
│   ├── assist2009_deep_irt/
│   └── assist2009_qdkt/
│
├── training/                      # Training scripts
│   ├── train_safe_models.sh       # Batch training shell script
│   └── wandb_*_train.py           # Individual model training entry points
│
├── data/                          # Datasets
│   ├── assist2009/                # Preprocessed sequences and 5-fold splits
│   └── raw/                       # Original raw dataset CSV
│
├── docs/                          # Documentation & cited literature
│   ├── KT_Report.pdf              # Study project report copy
│   └── references/                # Reference papers cited in report
│
└── legacy/                        # Archived preliminary 3-model study
    └── preliminary_study/
```

---

## 7. Setup & Execution Guide

### 7.1 Environment Setup
Activate the Python environment containing PyTorch (such as `myenv`):
```bash
conda activate myenv
# Or install dependencies
pip install -r requirements.txt
```

### 7.2 Running Evaluations
Execute tests via the unified CLI `run_evaluations.py`:

```bash
# Run all robustness tests (noise, truncation, forgetting)
python run_evaluations.py --suite robustness

# Run all educational validity tests (perturbation, continuity, initial_ks, convergence)
python run_evaluations.py --suite behavioral

# Run a specific test
python run_evaluations.py --test noise
python run_evaluations.py --test truncation
python run_evaluations.py --test forgetting
python run_evaluations.py --test perturbation --max-users 200
python run_evaluations.py --test continuity --max-users 200
python run_evaluations.py --test initial_ks
python run_evaluations.py --test convergence --max-concepts 50

# Run complete evaluation suite
python run_evaluations.py --suite all
```

Outputs are automatically saved to `results/robustness/`, `results/behavioral/`, and `results/plots/`.

---

## 8. References & Citation Map

- **[1]** C. Piech, J. Bassen, J. Huang, S. Ganguli, M. Sahami, L. Guibas, and J. Sohl-Dickstein, *"Deep Knowledge Tracing,"* in *NeurIPS*, vol. 28, 2015, pp. 505–513.  
- **[2]** C.-K. Yeung and D.-Y. Yeung, *"Addressing Two Problems in Deep Knowledge Tracing via Prediction-Consistent Regularization,"* in *Proc. 5th ACM L@S*, 2018, pp. 1–10.  
- **[3]** J. Zhang, X. Shi, I. King, and D.-Y. Yeung, *"Dynamic Key-Value Memory Networks for Knowledge Tracing,"* in *Proc. 26th WWW*, 2017, pp. 765–774.  
- **[4]** S. Pandey and G. Karypis, *"A Self-Attentive Model for Knowledge Tracing,"* in *Proc. 12th EDM*, 2019, pp. 384–389.  
- **[5]** Z. Liu, Q. Liu, J. Chen, S. Huang, and E. Chen, *"Enhancing Deep Knowledge Tracing with Auxiliary Tasks,"* in *Proc. ACM WWW*, 2023, pp. 4178–4187.  
- **[6]** J. Lee and C.-K. Yeung, *"Knowledge Query Network for Knowledge Tracing: How Knowledge Interacts with Skills,"* in *Proc. 9th ACM LAK*, 2019, pp. 491–500.  
- **[7]** C.-K. Yeung, *"Deep-IRT: Make Deep Learning Based Knowledge Tracing Explainable Using Item Response Theory,"* in *Proc. 12th EDM*, 2019, pp. 683–686.  
- **[8]** S. Kim, Q. Jiang, and R. V. Lindsey, *"Behavioral Testing of Knowledge Tracing Models,"* in *Proc. 16th EDM*, 2023.  
- **[9]** A. T. Corbett and J. R. Anderson, *"Knowledge Tracing: Modeling the Acquisition of Procedural Knowledge,"* *User Modeling and User-Adapted Interaction*, vol. 4, no. 4, pp. 253–278, 1995.  
- **[10]** S. Hochreiter and J. Schmidhuber, *"Long Short-Term Memory,"* *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.  
- **[11]** A. Vaswani et al., *"Attention Is All You Need,"* in *NeurIPS*, vol. 30, 2017, pp. 5998–6008.  
- **[12]** F. M. Lord, *Applications of Item Response Theory to Practical Testing Problems*, Lawrence Erlbaum Associates, 1980.  
- **[13]** Z. Liu, Q. Liu, J. Chen, S. Huang, B. Luo, J. Gao, and E. Chen, *"pyKT: A Python Library to Benchmark Deep Learning Based Knowledge Tracing Models,"* in *NeurIPS Datasets and Benchmarks Track*, 2022.  
- **[14]** J. Feng, M. Heffernan, and N. Heffernan, *"ASSISTments,"* 2009.  
- **[15]** A. Paszke et al., *"PyTorch: An Imperative Style, High-Performance Deep Learning Library,"* in *NeurIPS*, vol. 32, 2019, pp. 8024–8035.  

### Citation Map
| Citation | Cited in Report Sections |
| :--- | :--- |
| **[1] Piech et al. (DKT)** | §1.1, §2.1, §3–5 |
| **[2] Yeung & Yeung (DKT+)** | §2.2, §3–5 |
| **[3] Zhang et al. (DKVMN)** | §2.3, §3–5 |
| **[4] Pandey & Karypis (SAKT)** | §2.4, §3–5 |
| **[5] Liu et al. (ATDKT)** | §2.5, §3–5 |
| **[6] Lee & Yeung (KQN)** | §2.6, §3–5 |
| **[7] Yeung (Deep IRT)** | §2.7, §3–5 |
| **[8] Kim et al. (Behavioral Testing)** | §1.2, §4.0, §4.1–4.5 |
| **[9] Corbett & Anderson (BKT)** | §1.1 |
| **[10] Hochreiter & Schmidhuber (LSTM)** | §2.1, §2.5, §2.6 |
| **[11] Vaswani et al. (Transformer Attention)** | §2.4 |
| **[12] Lord (IRT)** | §2.7 |
| **[13] Liu et al. (pyKT Library)** | §1.5 |
| **[14] Feng et al. (ASSISTments 2009)** | §1.4 |
| **[15] Paszke et al. (PyTorch)** | §1.5 |

