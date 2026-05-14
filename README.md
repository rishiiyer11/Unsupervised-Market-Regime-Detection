# Latent Market Regime Detection
### A Comparative Study of Gaussian Mixture Models and Autoencoder-Based Regime Detection in Stock Market Data

> *Can unsupervised learning identify structural market states without any labeled ground truth?*

---

## Overview

Financial markets are fundamentally non-stationary systems. This project applies two unsupervised learning methods to **33 years of daily SPY data** (1993–2026) to detect latent market regimes — without any labeled supervision.

The two models compared:

- **Gaussian Mixture Model (GMM)** — a probabilistic approach that assigns soft regime memberships via EM
- **Autoencoder + k-means (AE)** — a deep neural network that learns a compressed latent representation, followed by k-means clustering

The dataset spans **8,270 trading days** and covers multiple full market cycles, including the dot-com bust, the 2008 Global Financial Crisis, the COVID-19 crash, and the rate-hike-driven volatility of 2022–2024.

---

## Features

The model ingests an **11-dimensional feature vector** per trading day:

| Category | Features |
|---|---|
| Returns | `return_1d`, `return_5d` |
| Volatility | `vol_10d`, `vol_21d`, `vol_63d` |
| Momentum | `mom_21d`, `mom_63d` |
| Market Microstructure | `vol_ratio`, `range_norm` |
| Technical Indicators | `rsi_14`, `bb_width` |

All features were standardized to zero mean and unit variance prior to model training.

---

## Methods

### Method 1: Gaussian Mixture Model (GMM)

- Fits a mixture of $k$ multivariate Gaussians via Expectation-Maximization
- Returns **soft posterior probabilities** over regimes per day — not hard binary assignments
- Component means $\mu_j$ directly encode the average feature fingerprint of each regime
- Final model: **k = 4** (overriding BIC/AIC preference for k = 8; see [Model Selection](#model-selection))

### Method 2: Autoencoder + k-means

- Encoder: $\mathbb{R}^{11} \rightarrow \mathbb{R}^{8}$ bottleneck via `11 → 128 → 64 → 32 → 8`
- Decoder: symmetric reconstruction back to $\mathbb{R}^{11}$
- Trained for 500 epochs with AdamW + cosine annealing; final MSE loss: **0.025**
- k-means applied to the 8-dimensional latent space; **k = 4** for direct comparison

---

## Results

### GMM — Four Interpretable Market Regimes

| Regime | Label | Days | Mean Return (%) | Volatility (%) | Sharpe |
|---|---|---|---|---|---|
| 0 | Bear | 1,980 | −0.43 | 19.4 | −2.23 |
| 1 | Calm Bull | 3,560 | +0.24 | 7.9 | +3.04 |
| 2 | Crisis / Crash | 627 | +0.07 | 45.7 | +0.16 |
| 3 | Strong Bull | 2,103 | +0.45 | 16.5 | +2.70 |

The GMM's Crisis regime concentrates around the 2008–09 GFC and the 2020 COVID crash; the Bear regime covers the 2001–02 dot-com bust and parts of 2022; the 2013–2019 bull run is dominated by Calm Bull and Strong Bull.

### Autoencoder — Finer Bull Market Granularity

| Regime | Label | Days | Mean Return (%) | Volatility (%) | Sharpe |
|---|---|---|---|---|---|
| 0 | Strong Quiet Bull | 1,429 | +0.54 | 7.5 | +7.25 |
| 1 | Ultra Calm Bull | 711 | +0.49 | 5.7 | +8.66 |
| 2 | Crisis / Bear | 2,723 | −0.89 | 26.0 | −3.43 |
| 3 | Normal | 3,407 | +0.67 | 15.0 | +4.49 |

The AE splits the bull market into two statistically separable quiet regimes, while merging the GMM's separate Bear and Crisis states into a single large stress regime.

---

## Evaluation

### Statistical Separation

| Model | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | ANOVA F |
|---|---|---|---|---|
| GMM | 0.152 | 1,533.4 | 1.880 | 33.83 |
| AE + k-means | **0.216** | **4,610.8** | **1.357** | **168.63** |

The AE dominates all geometric cluster quality metrics — 3× higher Calinski-Harabasz, 42% higher silhouette score — reflecting its nonlinear representational advantage.

### Temporal Coherence

| Metric | GMM | AE |
|---|---|---|
| Mean run length (days) | **6.40** | 3.75 |
| Switch rate (per day) | **0.156** | 0.266 |
| Total transitions | **1,292** | 2,202 |

The GMM wins decisively on stability. Its Calm Bull regime persists day-to-day with **88% probability**; the AE's equivalent persists at only 68%. For regime-conditional investment decisions, the GMM's longer-duration signals are considerably more actionable.

---

## Bonus: Anomaly Detection via Reconstruction Error

A secondary output of the autoencoder is its **per-day reconstruction error** — a natural unsupervised anomaly signal. Days the model struggles to reconstruct are days that look unlike anything in the training distribution.

Top anomalous days (no labeled supervision used):

| Date | Reconstruction Error | Event |
|---|---|---|
| 1997-10-29 | 0.268 | Asian Financial Crisis / LTCM |
| 2025-05-08 | 0.225 | 2025 volatility cluster |
| 2008-11-03 | 0.156 | Global Financial Crisis |
| 2009-02-05 | 0.153 | GFC recovery period |
| 2025-04-10 | 0.141 | 2025 volatility cluster |

The model independently recovers every major market dislocation of the past 30 years with no knowledge of what a "crisis" looks like — strong evidence of genuine learned latent structure.

---

## Model Selection

Both BIC and AIC selected **k = 8**, declining monotonically with no elbow. The final models were manually set to **k = 4**, for three reasons:

1. BIC/AIC optimize for statistical fit, not economic meaning
2. Financial return data contains genuine statistical heterogeneity that is not "regimes" — single extraordinary days can justify their own components without representing structural states
3. The ln(*n*) penalty grows too slowly to prevent fragmentation in high-dimensional mixture models

A four-regime taxonomy (calm bull, trending bull, bear, crisis) corresponds to how economists actually think about structural market conditions — and the results justify it.

> **Key lesson:** Statistical optimality and economic interpretability are not the same objective.

---

## Key Findings

**The two models reveal a fundamental trade-off:**

- The **AE** achieves superior statistical cluster quality (3× higher Calinski-Harabasz, 5× higher ANOVA F) by discovering nonlinear structure the GMM cannot capture
- The **GMM** produces more temporally stable and interpretable regime assignments, better suited for regime-conditional decision-making
- Neither model is strictly superior — the right choice depends on whether the priority is representational richness or operational stability

---

## Dependencies

```
numpy
pandas
scikit-learn
torch
yfinance
matplotlib
seaborn
scipy
```

---

## Data

Daily adjusted closing prices for SPY downloaded via `yfinance`, covering **1993-01-29 through 2026-03-10** (8,334 raw trading days; 8,270 after feature construction).

---

## Report

The full project write-up is available in [`regime_detection_report.pdf`](./regime_detection_report.pdf).

*EEC 289A: Unsupervised Learning — Rishi Iyer, March 2026*

---

## References

1. Hamilton, J. D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle. *Econometrica*, 57(2), 357–384.
2. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the Dimensionality of Data with Neural Networks. *Science*, 313(5786), 504–507.
3. McNeil, A. J., Frey, R., & Embrechts, P. (2015). *Quantitative Risk Management*. Princeton University Press.
4. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer.
5. Stock, J. H., & Watson, M. W. (1991). A Probability Model of the Coincident Economic Indicators. Cambridge University Press.
