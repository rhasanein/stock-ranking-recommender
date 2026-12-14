# Stock Ranking Recommender: Momentum vs. Mean Reversion

**Can machine learning tell a retail trader which classic strategy to trust next month?**

Each month, this project ranks large-cap US stocks by expected next-month return, framing trading as a **recommender-system problem** scored with **NDCG** instead of a point-forecasting problem. Two well-known signals compete. *Momentum* says last month's winners keep winning, and *mean reversion* says they fall back. Eight learned models, from linear regression to an LSTM, try to predict which signal will rank stocks better from market-regime features.

The project also shows how a look-ahead leak can make every model look like an oracle, and how fixing it changes the conclusions.

<p align="center"><img src="figures/test_ndcg_lagged.png" width="640" alt="Test NDCG by model with leak-free features"></p>

## Highlights

- **End-to-end pipeline:** 15 years of Yahoo Finance prices (2010 to 2024), monthly returns, 8 engineered regime features, a chronological train/validation/test split, and 8 learned models (linear and logistic regression, decision tree, KNN, random forest, XGBoost, PyTorch MLP, PyTorch LSTM).
- **Found and fixed a look-ahead leak.** In the original version, three features were computed from the same month being ranked, and the target turned out to be identical to `mom_1m − mr_1m`. Every model scored the hindsight ceiling (0.874). With features lagged by one month, honest scores range from 0.78 to 0.85.
- **Honest result:** with leak-free features, the MLP scored **0.844 test NDCG**, **7.8% above momentum**, and tree ensembles overfit badly. Across 10 seeds, though, the MLP averaged **0.818 ± 0.010**, which is on par with the simple mean-reversion rule (0.823). The 12-month test set is too small to separate them.

## Problem

Most ML tools for individual traders predict a single stock's return. Institutions instead build **ranked lists** of assets. This project asks a narrower and more answerable question: *each month, should a trader rank stocks by momentum or by mean reversion?*

- **Universe:** AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, JPM, V, UNH. META is dropped by the 90% data-coverage filter because it listed in 2012, which leaves 9 stocks.
- **Data:** Daily adjusted closes from 2010 to 2024, converted to month-end monthly returns (174 months).
- **Split (chronological):** Train through 2021 (130 months), validation 2022 to 2023 (24 months), test 2024 (12 months).

## Method

**Ranking signals.** Momentum ranks stocks by last month's return, and mean reversion ranks them by its negative.

**Metric.** NDCG compares the predicted ranking against realized next-month returns, shifted to be non-negative so they can act as relevance scores. A score of 1.0 is a perfect ranking.

**Features (8 per month)**, all measured on the most recent fully observed month:

| Feature | Description |
|---|---|
| `mom_1m`, `mom_3m`, `mom_6m` | NDCG a momentum ranking achieved, using 1, 3 or 6-month lookback signals |
| `mr_1m`, `mr_3m`, `mr_6m` | The same for mean reversion |
| `volatility` | Cross-sectional standard deviation of returns |
| `avg_corr` | Average pairwise stock correlation over the prior 6 months |

**Target.** `NDCG(momentum) − NDCG(mean reversion)` for the month being ranked.

**From prediction to ranking.** A model's score *p* becomes a blend weight α = sigmoid(*p*), and the ranking signal is α · momentum + (1 − α) · mean reversion. Because mean reversion is the negative of momentum, this is (2α − 1) × last month's returns. In practice the model **chooses momentum when p > 0 and mean reversion when p < 0**.

**Reference points.**
- *Oracle (hindsight):* picks whichever signal actually won each month. This is the ceiling for this strategy family.
- *Adaptive Blend:* a rule with no learned parameters, α = mom_1m / (mom_1m + mr_1m). With lagged features, it amounts to "use whichever signal won last month."

## Results

### Leak-free features (`LAG_FEATURES = True`)

| Model | Train | Val | Test (2024) |
|---|---:|---:|---:|
| *Oracle (hindsight ceiling)* | *0.8700* | *0.8996* | *0.8744* |
| Adaptive Blend (rule) | 0.7997 | 0.7908 | **0.8533** |
| **MLP** (PyTorch, seed 42) | 0.8275 | 0.8470 | **0.8436** |
| ↳ MLP, mean ± std over 10 seeds | 0.8196 ± 0.018 | 0.8450 ± 0.010 | 0.8182 ± 0.010 |
| Decision Tree | 0.8222 | 0.8279 | 0.8328 |
| Logistic Regression | 0.8134 | 0.8429 | 0.8298 |
| Linear Regression | 0.8192 | 0.8437 | 0.8247 |
| Mean Reversion (rule) | 0.7947 | 0.8338 | 0.8230 |
| Random Forest | 0.8510 | 0.8550 | 0.8122 |
| XGBoost | 0.8648 | 0.8606 | 0.8082 |
| KNN (k=5) | 0.8342 | 0.8420 | 0.7932 |
| Momentum (rule) | 0.7999 | 0.8047 | 0.7824 |
| LSTM | 0.7999 | 0.8047 | 0.7824 |

Source: [`results/results_lagged.csv`](results/results_lagged.csv) and [`results/mlp_seeds_lagged.csv`](results/mlp_seeds_lagged.csv).

<p align="center"><img src="figures/train_vs_test_lagged.png" width="760" alt="Train vs test NDCG"></p>

### Original features, with the leak (`LAG_FEATURES = False`)

| Model | Test (2024) |
|---|---:|
| Oracle, Adaptive Blend, Linear/Logistic Regression, KNN, Random Forest, XGBoost, MLP | 0.8744 (all identical) |
| Decision Tree | 0.8711 |
| Mean Reversion | 0.8230 |
| Momentum, LSTM | 0.7824 |

Seven different models land on exactly the hindsight-oracle score, and the MLP does so on all 10 seeds. That pattern is the giveaway: the features already contain the answer. Source: [`results/results_original.csv`](results/results_original.csv).

## Key findings

1. **The leak dominated everything.** `mom_1m` and `mr_1m` were the NDCG each signal earned *in the month being ranked*, so the target equaled `mom_1m − mr_1m` exactly, and the notebook asserts this. Any model that could learn the sign of that difference matched the oracle. Lagging the features by one month removes the leak.
2. **With honest features, the problem is hard.** The gap between the best rule (0.853) and the oracle (0.874) is small, but no learned model reliably beats simple mean reversion on 2024. The MLP's seed-42 score of 0.844 sits above its 10-seed range of 0.794 to 0.825 on the same data, so it is best read as a favorable draw.
3. **Tree ensembles overfit.** XGBoost and Random Forest have the highest train and validation scores but lose 0.04 to 0.06 NDCG on test. Small, regularized models (MLP, logistic regression, a shallow tree) generalize better with only 130 training months.
4. **Mean reversion beat momentum** in the validation and test years (0.834 vs. 0.805 on val, 0.823 vs. 0.782 on test) for this concentrated 9-stock universe.
5. **The LSTM collapsed to momentum.** Its mean predicted return was positive every month, so it always chose momentum and scored identically to that baseline.
6. **Small test set.** 2024 is only 12 rankings, and a single month can move a model's average by about 0.01. Treat test differences under about 0.02 as noise.

## Reproduce

```bash
git clone https://github.com/rhasanein/stock-ranking-recommender.git
cd stock-ranking-recommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebooks && jupyter notebook stock_ranking.ipynb
```

Run all cells. The first run downloads prices from Yahoo Finance and caches them in `data/monthly_prices.csv`. To reproduce the leaky class-project numbers, set `LAG_FEATURES = False` in the first code cell. Results tables are written to `results/` and figures to `figures/`, with a `_lagged` or `_original` suffix.

Tested with Python 3.13, pandas 3.1, scikit-learn 1.10, XGBoost 3.4, PyTorch 2.15 and yfinance 1.8. Yahoo occasionally revises historical prices, so later downloads may shift scores slightly.

## Repository layout

```
notebooks/stock_ranking.ipynb   Full pipeline: data, features, models, evaluation, figures
results/                        CSV results tables (leak-free and original features)
figures/                        Generated plots
requirements.txt
```

## Limitations and next steps

- Only 9 mega-cap stocks and a single test year. A rolling, walk-forward evaluation over many years would give much tighter estimates.
- Features are purely price-based. Fundamentals such as earnings growth and valuation ratios are a natural next step.
- NDCG measures ranking quality, not profit. A long-short backtest with transaction costs would test whether the rankings are tradeable.
- Graph neural networks could model inter-stock relationships that `avg_corr` only approximates.

## Background

This started as a team final project for **CS 129: Introduction to Machine Learning** at Stanford. The numbers reported for the course came from an earlier version of the code, before the look-ahead leak was found. The cleaned pipeline, leak fix, re-evaluation and seed-robustness analysis in this repository were added afterwards.

### References

- De Rossi, G., Kolodziej, J., Brar, G. (2020). A recommender system for active stock selection. *Computational Management Science*. doi:10.1007/s10287-018-0342-9
- Sengupta, A., Jana, P., Dutta, P. N., Mukherjee, I. (2024). Optimal stock allocation for an automated portfolio recommender system. *Expert Systems With Applications*, 242, 122857.
- Millea, A. (2023). Deep Reinforcement Learning for Trading: A Critical Survey. *Data*, 6(11), 119.

*Not investment advice.*
