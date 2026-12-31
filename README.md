# FOCuS – Fast Online Changepoint Detection via Functional Pruning CUSUM Statistics

A from-scratch Python implementation (v2) of **FOCuS** (*Fast Online Changepoint Detection via Functional Pruning CUSUM Statistics*), based on Romano, Eckley, Fearnhead, and Rigaill (*Journal of Machine Learning Research*, 2023).

Developed as a **Master of Engineering (M.E.) Mini Project (ME02000141)** in Information Technology at **L.D. College of Engineering, Ahmedabad** (Gujarat Technological University), Academic Year 2026–27.

---

## Overview

Classical Page-CUSUM changepoint detection requires prior knowledge of the expected change magnitude and runs in $O(n^2)$ time. **FOCuS** solves both limitations by maintaining a piecewise quadratic function $Q_n(\mu)$ over all possible change magnitudes and removing dominated pieces via functional pruning, reducing the total runtime to **$O(n \log n)$** amortized complexity (or $O(\log n)$ per update).

### v2 Revision Highlights
1. **FOCuS Algorithm 2 (GLR, Unknown Mean):** Uses sufficient statistics to estimate both pre- and post-change means online, replacing FOCuS0 on real-world benchmarks.
2. **Clarified Latency Benchmarking:** Separately measures *pre-processing* (cold-start first observation) vs. *post-processing* (steady-state average per observation) latency.
3. **Local vs. Online (Google Colab) Comparison:** Empirical timing comparison documenting network and shared-VM overhead across environments.

---

## Algorithms Implemented

| Property | FOCuS0 (Algorithm 1) | FOCuS (Algorithm 2) |
| :--- | :--- | :--- |
| **Pre-change mean** | Must be known | Unknown (estimated online) |
| **Test statistic** | CUSUM | GLR (Generalized Likelihood Ratio) |
| **Complexity** | $O(\log n)$ per update | $O(\log n)$ per update |
| **Usage** | Baseline / inner engine | Primary detector for TCPD real-world benchmarks |

---

## Benchmark Results

### 1. Real-World TCPD Validation (FOCuS Algorithm 2)
Evaluated on 7 datasets from the **Time Series Change Point Dataset (TCPD)** (van den Burg & Williams, 2020) using annotator 6 ground truth, robust MAD-based $\hat{\sigma}$ estimation from the first 20% of each series, tolerance $= \max(5, 5\% \cdot n)$, and threshold $\lambda = 8.0$ ($\lambda = 4.0$ for short series with $n < 50$).

| Dataset | Domain | $n$ | True CPs | Det | F1 | Precision | Recall | Delay | $\hat{\sigma}$ |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `brent_spot` | Oil price | 500 | [219, 230, 288] | 3 | 0.667 | 0.667 | 0.667 | 3.0 | 1.483 |
| `co2_canada` | Environment | 215 | [80, 107] | 2 | 1.000 | 1.000 | 1.000 | 2.5 | 0.214 |
| `homeruns` | Sports | 118 | [18, 60] | 2 | 1.000 | 1.000 | 1.000 | 4.0 | 1.483 |
| `jfk_passengers` | Air traffic | 402 | [299] | 1 | 1.000 | 1.000 | 1.000 | 5.0 | 2.965 |
| `lga_passengers` | Air traffic | 402 | [169, 296, 384] | 3 | 1.000 | 1.000 | 1.000 | 3.7 | 1.483 |
| `debt_ireland` | Economics | 21 | [8, 15] | 2 | 1.000 | 1.000 | 1.000 | 1.0 | 0.741 |
| `gdp_croatia` | Economics | 55 | [14] | 1 | 1.000 | 1.000 | 1.000 | 3.0 | 0.519 |

- **Mean F1:** `0.952` | **Mean Precision:** `0.952` | **Mean Recall:** `0.952`
- **F1 ≥ 0.8:** 6 / 7 datasets | **F1 ≥ 0.5:** 7 / 7 datasets

### 2. Synthetic & Streaming Experiments
| Experiment | Configuration | F1 | Delay |
| :--- | :--- | :---: | :---: |
| **Single CP** | $n = 600$, $\mu: 0 \to 2$, $\lambda = 8.0$ | `1.000` | ~8 steps |
| **Multiple CPs (with reset)** | $n = 1000$, 3 CPs ($t = [200, 500, 750]$), $\lambda = 8.0$ | `0.857` | ~12 steps |
| **Real-Time Stream** | $n = 550$, 5 regimes, 4 CPs ($t = [150, 250, 370, 450]$) | `>0.96` | ~10 steps |

### 3. Speed & Latency (FOCuS Alg. 2 vs. Classical CUSUM)
Measured with $N = 20$ repetitions (median reported) on a Gaussian stream ($\sigma = 1.0$), Intel Core i7-12th Gen, 8 GB RAM, Windows 11.

| $n$ | Pre-processing ($\mu$s/obs) | Post-processing ($\mu$s/obs) | FOCuS (ms) | CUSUM (ms) | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 50 | ~2.1 | ~1.8 | ~0.09 | ~0.05 | ~0.6× |
| 100 | ~2.3 | ~2.0 | ~0.18 | ~0.20 | ~1.1× |
| 200 | ~2.5 | ~2.4 | ~0.40 | ~0.80 | ~2.0× |
| 500 | ~3.1 | ~2.9 | ~1.15 | ~5.00 | ~4.3× |
| 1000 | ~4.0 | ~3.6 | ~2.75 | ~20.0 | ~7.3× |

*Note: Correctness metrics are identical between local and Google Colab runs for a fixed random seed, while Colab typically exhibits ~2–4× timing overhead due to shared VM resources.*

---

## Tech Stack

- **Language:** Python 3.10 / 3.11
- **Libraries:** `numpy`, `scipy`, `matplotlib` (plus standard library: `time`, `json`, `zipfile`, `os`)
- **Environments:** Jupyter Notebook (VS Code / local) & Google Colab
- **Dataset:** `TCPD-master.zip` (Time Series Change Point Dataset)

---

## Notebook Structure (`FOCuS_Online_CPD.ipynb`)

| Cell | Section | Description |
| :---: | :--- | :--- |
| 1 | Install & Import | Libraries and reproducibility seed |
| 2 | Core Data Structure | `Quadratic` class representing $f(\mu) = a\mu^2 + b\mu + c$ |
| 3 | FOCuS0 Algorithm | Algorithm 1 — known pre-change mean |
| 4 | FOCuS Algorithm | Algorithm 2 — GLR with unknown pre-change mean |
| 5 | Evaluation Metrics | Precision, Recall, F1 Score, and Detection Delay |
| 6 | TCPD Loader | Load 7 real-world time series directly from `TCPD-master.zip` |
| 7 | TCPD Validation | Accuracy benchmarks and plots across 7 datasets |
| 8 | Synthetic Experiments | Single and multiple changepoint tests |
| 9 | Speed Measurement | Pre-processing vs. post-processing latency & CUSUM speedup |
| 10 | Environment Comparison | Local vs. Google Colab timing benchmark |
| 11 | Real-Time Stream | Online `RealTimeMonitor` simulation |
| 12 | Summary | Full results table |

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/VirajPareghi/](https://github.com/VirajPareghi/)<your-repo-name>.git
   cd <your-repo-name>
