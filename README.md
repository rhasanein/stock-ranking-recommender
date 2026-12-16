<img src="assets/logo.svg" width="400" alt="ranked">

a stock ranking recommender that learns, month by month, whether to trust momentum or mean reversion, scored with ndcg

# the question
most ml tools for retail traders predict one stock's return. institutions build ranked lists instead. so this reframes trading as a recommender problem:

each month, should you rank stocks by **momentum** (last month's winners keep winning) or by **mean reversion** (they fall back)?

data: 15 years of yahoo finance prices (2010–2024), monthly returns for 9 large caps (aapl, msft, googl, amzn, nvda, tsla, jpm, v, unh; meta drops out for missing early data)

split: train ≤ 2021, validation 2022–2023, test 2024 (chronological, no shuffling)

# 1. features
eight regime features per month, all measured on the most recent fully observed month:
- `mom_1m`, `mom_3m`, `mom_6m`: ndcg a momentum ranking earned (1, 3, 6-month lookback)
- `mr_1m`, `mr_3m`, `mr_6m`: the same for mean reversion
- `volatility`: cross-sectional spread of returns
- `avg_corr`: average pairwise correlation over the prior 6 months

target: ndcg(momentum) − ndcg(mean reversion) for the month being ranked

# 2. models
8 learned models: linear regression, logistic regression, decision tree, knn, random forest, xgboost, pytorch mlp, pytorch lstm

each model outputs a score p. α = sigmoid(p) blends the two signals, and since mean reversion is just −momentum, the model is really choosing momentum when p > 0 and mean reversion when p < 0

reference points: always-momentum, always-mean-reversion, an adaptive blend rule (trust whichever won last month), and a hindsight oracle (the ceiling)

# 3. the leak
the first version computed `mom_1m`, `mr_1m` and `volatility` from the same month being ranked. that made the target exactly `mom_1m − mr_1m`, so 7 models tied the hindsight oracle at 0.874 test ndcg

fix: lag every feature by one month (`LAG_FEATURES = True`). the notebook keeps the leaky version behind a flag so you can see the difference

# 4. results
test ndcg, 2024, leak-free features:

| model | train | val | test |
|---|---:|---:|---:|
| *oracle (hindsight)* | *0.870* | *0.900* | *0.874* |
| adaptive blend (rule) | 0.800 | 0.791 | 0.853 |
| mlp (seed 42) | 0.828 | 0.847 | 0.844 |
| mlp (10 seeds, mean ± std) | 0.820 ± 0.018 | 0.845 ± 0.010 | **0.818 ± 0.010** |
| decision tree | 0.822 | 0.828 | 0.833 |
| logistic regression | 0.813 | 0.843 | 0.830 |
| linear regression | 0.819 | 0.844 | 0.825 |
| mean reversion (rule) | 0.795 | 0.834 | 0.823 |
| random forest | 0.851 | 0.855 | 0.812 |
| xgboost | 0.865 | 0.861 | 0.808 |
| knn (k=5) | 0.834 | 0.842 | 0.793 |
| momentum (rule) | 0.800 | 0.805 | 0.782 |
| lstm | 0.800 | 0.805 | 0.782 |

full tables: [`results/`](results/)

<img src="figures/test_ndcg_lagged.png" width="620" alt="test ndcg by model">

findings:
- the mlp averages 0.818 across 10 seeds, +4.6% over momentum and about level with plain mean reversion (0.823)
- xgboost and random forest score highest on train and val but lose 0.04–0.06 on test. with 130 training months, small regularized models generalize better
- mean reversion beat momentum in both held-out periods for this concentrated universe
- the lstm always predicted a positive mean return, so it collapsed to momentum
- 2024 is only 12 rankings, so test gaps under ~0.02 are noise

<img src="figures/train_vs_test_lagged.png" width="720" alt="train vs test ndcg">

# run it
```bash
git clone https://github.com/rhasanein/stock-ranking-recommender.git
cd stock-ranking-recommender
pip install -r requirements.txt
cd notebooks && jupyter notebook stock_ranking.ipynb
```
the first run downloads prices and caches them in `data/`. set `LAG_FEATURES = False` to reproduce the leaky numbers. tested on python 3.13 with pytorch 2.15, scikit-learn 1.10, xgboost 3.4

# next
walk-forward evaluation over many years, fundamental features (earnings growth, valuation), a long-short backtest with transaction costs, and graph models for inter-stock structure

# background
started as a final project for cs 129 (introduction to machine learning) at stanford. the numbers reported for the course came from an earlier version of the code, before the look-ahead leak was found. the cleaned pipeline, leak fix, re-evaluation and seed-robustness analysis here were added afterwards

references: de rossi, kolodziej & brar (2020), *a recommender system for active stock selection*, computational management science · sengupta et al. (2024), *expert systems with applications* 242 · millea (2023), *deep reinforcement learning for trading: a critical survey*, data 6(11)

*not investment advice*
