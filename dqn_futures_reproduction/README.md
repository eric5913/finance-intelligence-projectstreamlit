# Reproduction: "A deep Q-learning based algorithmic trading system for commodity futures markets"

Massahi, M., & Mahootchi, M. (2024). *Expert Systems With Applications*, 237, 121711.
https://doi.org/10.1016/j.eswa.2023.121711

Multi-agent **GRU-DQN** and **GRU-DDQN** (one Q-network per action, 9 actions) trading a
futures position with margin, transaction cost and margin calls, evaluated against
Buy&Hold, Sell&Hold, Zero-Intelligence and Momentum with AR / MDD / Sortino.

## Quick start

```bash
pip install -r requirements.txt          # numpy, pandas, scikit-learn, matplotlib, torch (CPU is fine)
python train.py --quick                  # ~1 min smoke test on the real data
python train.py --algo both --seed 0     # full run (3 episodes), ~40-60 min per algorithm on a laptop CPU
python report.py                         # Table 5 / Table 7 / Fig. 5-9 analogues from results/real/
```

Results of the runs reported in the presentation are already in `results/real/`
(`*.pkl` metrics & curves, `*.pt` trained networks, `log_*.txt`, `table5.csv`, figures),
so `python report.py` reproduces all tables and figures without retraining.

## Data (substitute for the confidential IME data)

The paper's data (tick-by-tick LOB + trades of Iran Mercantile Exchange gold-coin futures,
2013-2018) is declared **confidential**. Substitute:

| | Paper | This reproduction |
|---|---|---|
| Underlying | Gold coin (Iran Mercantile Exchange) | Gold, XAU/USD (global OTC market, Dukascopy) |
| Raw data | tick-by-tick trades + LOB | tick-by-tick best bid / best ask quotes |
| Period | 2013-2018 | 2013-01-01 .. 2018-06-19 |
| Snapshot | 30 minutes | 30 minutes (62,030 bars) |
| Contracts | 32 semi-annual contracts, 25 train / 7 test | 32 consecutive equal blocks (~2 months, 1,938 bars), 25 train / 7 test |
| OBI | bid depth volume / ask depth volume | # mid up-ticks / # mid down-ticks in the bar (feed has no volumes) |

Raw ticks: https://github.com/FX-Data/FX-Data-XAUUSD-DS (branches `XAUUSD-2013` .. `XAUUSD-2018`).
`build_dataset.py` turns them into `data/xauusd_30min_2013_2018.csv.gz` (shipped; no need to rerun).
Contract economics are re-expressed in USD keeping the paper's ratios: margin 20% (5x leverage),
contract = 100 oz, TC = $20/contract (~0.015% of notional, like 30,000 Rials on a gold-coin contract),
initial capital $1,000,000. Sortino risk-free rate: 1% (USD) instead of 15% (Rial).

## Files

| File | Paper |
|---|---|
| `config.py` | Table 4 hyper-parameters |
| `build_dataset.py`, `data.py` | Section 3.1 (data, 32 contracts, train/test split) |
| `features.py` | Table 2 features (LR, MA, RSI, SAR, CCI, ATR, BAP, BBP, OBI) + Robust Scaler (10-90%) |
| `simulator.py` | Algorithm 1 + Eq. (1)-(7) |
| `networks.py` | Section 4.1: GRU(90, tanh) -> GRU(45, ELU) -> Dense(1), one per action |
| `agent.py` | Algorithm 2 (DQN) and Algorithm 3 (DDQN), experience replay, epsilon-greedy |
| `benchmarks.py` | B&H, S&H, ZI, MO |
| `metrics.py` | AR, MDD, Sortino (Eq. 5-6) |
| `train.py` / `report.py` | experiment driver / Table 5, Table 7, Fig. 5-9 analogues |

## Algorithm 1 errata (found while reproducing)

Copying Appendix 1 literally destroys capital, so `simulator.py` implements its intent:

* **Lines 10 and 24** - `Next_Cash <- CC + (Next_Margin - CM) - ...`: when a position is reduced the
  released margin is *subtracted* from cash. Must be `CC - (Next_Margin - CM)`.
  (Literal copy: capital 1.0e9 -> 4.4e6 Rials after one "-0.5" action.)
* **Line 36** - `(target - I) * sign(I)`: no margin is posted when I = 0.
* **Lines 45-47** - margin-call loop liquidates contracts without releasing their margin, so cash can
  never become positive again.
* Line 2 rounds the buy volume *up* (round), so a full position leaves negative cash and triggers a
  margin call immediately; we use floor.

## Implementation choices not specified in the paper

* Number of training episodes E = 3 over the 25 training contracts (not reported in the paper; limited by CPU time).
* epsilon decrement eps_d (not reported): chosen so epsilon goes 1 -> 0 linearly over the first 80% of updates
  (decrement after every training step, Alg. 3 line 20).
* "Train the GRU networks given (s, Y)": one epoch of mini-batch (32) Adam per training step (Keras `fit` default).
* No bootstrapping on the last transition of a contract (maturity); all strategies offset at maturity.
* Inventory enters the state as its margin share of capital (scale-free); paper does not say how it is scaled.
* Execution at the 30-min mid price; spread is not charged (paper: price impact ignored, TC = commission).
* DDQN target follows the paper literally: `max_a' Q2(s', a')` (Hasselt 2010 tabular form).
* Paper averages 10 independently initialised networks; we report the mean over the seeds in `results/real/`.
* Output layer of each Q-network initialised near zero (uniform +-1e-3, `networks.OUT_INIT`). With the default
  Glorot init, Q starts at +-0.3 while rewards are ~1e-3 per step; with alpha_B = 0.1 the random initial gaps
  between actions survive training and the agent over-trades (hold share 50-65% vs. 74-79% in the paper's Table 7).
  That ablation run is kept in `results/real_glorot_init/`.

## Experiments in `results/`

| folder | setting |
|---|---|
| `real/` | main result, with transaction cost (Table 5 analogue) |
| `real_notc/` | transaction cost = 0 (Table 6 analogue), `--no_tc` |
| `real_glorot_init/` | ablation: Glorot-initialised output layer |

`python diagnose.py real` prints hold share, trades per day and gross (pre-cost) vs net return per run.
Run time on a 2-core cloud CPU: ~35-40 min per algorithm per seed (3 episodes).

## Changes vs. the first (vibe-coded) version

1. Simulator: errata above (the old version copied them -> DQN lost ~100% on every contract).
2. Q-network: NumPy MLP -> GRU (PyTorch), Section 4.1 architecture.
3. epsilon was decremented every *step* (reached 0 after 10k of ~50k steps of the replay pre-fill) -> per training update.
4. ERM pre-fill used training & epsilon decay -> pure random exploration without training.
5. Data: synthetic random walk (nothing to learn by construction) -> real gold tick data.
6. Evaluation: 3 identical greedy runs of one network -> independent seeds.

---

## Streamlit 웹앱

`app.py`를 통해 저장된 GRU-DQN/DDQN 가중치의 실제 추론을 웹에서 실행할 수 있습니다. 설치 및 Streamlit Community Cloud 배포 방법은 [`DEPLOYMENT.md`](DEPLOYMENT.md)를 참고하세요.
