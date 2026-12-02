"""
Configuration / hyper-parameters.

Paper: Massahi & Mahootchi (2024), "A deep Q-learning based algorithmic trading
system for commodity futures markets", Expert Systems With Applications 237, 121711.

Algorithm hyper-parameters are copied from Table 4. The problem-setting
values are re-expressed for the substitute data (XAU/USD, US-dollar based)
while keeping the paper's economics (20% margin -> 5x leverage, transaction
cost ~0.015% of notional, same capital-to-contract ratio).
"""

from dataclasses import dataclass


@dataclass
class ProblemConfig:
    MR: float = 0.20            # Required margin rate (Table 4: 20%)
    CS: int = 100               # Contract size: 100 troy oz (COMEX GC)  [paper: 10 gold coins]
    TCR: float = 20.0           # Transaction cost per contract (USD)     [paper: 30,000 Rials ~0.015% of notional]
    IC: float = 1_000_000.0     # Initial capital (USD)                   [paper: 1e9 Rials]
    N_F: int = 9                # Number of market representative features (Table 2)
    SW: int = 10                # Sliding window used to build a state (Table 4)


@dataclass
class DQNConfig:
    alpha_bellman: float = 0.1    # alpha_B, learning rate in the Bellman update (Eq. 9)
    gamma: float = 0.95           # discount factor
    n_erm: int = 10_000           # experience replay memory size
    train_interval: int = 100     # TI
    batch_size: int = 2_000       # N_B
    alpha_adam: float = 1e-4      # Adam learning rate
    huber_delta: float = 0.002    # Huber loss delta
    fit_minibatch: int = 32       # Keras .fit() default mini-batch used to fit (s, Y) pairs
    epsilon_start: float = 1.0
    epsilon_end: float = 0.0      # "smoothly decreases to 0" (Section 3.5)
    explore_fraction: float = 0.8 # eps_d chosen so eps reaches 0 after 80% of the training updates


ACTIONS = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)

# Paper uses 15% (Iranian Rial, continuously compounded). For USD data we use
# the 2013-2018 average US 3-month T-bill rate (~1%). Set to 0.15 to mimic the paper.
RISK_FREE_RATE = 0.01

N_CONTRACTS = 32   # Section 3.1: 32 consecutive contracts
N_TRAIN = 25       # contracts 1-25 train/validation, 26-32 out-of-sample test
