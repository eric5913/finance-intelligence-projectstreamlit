"""
Performance measures (Section 3.3):
  AR  - Annualized Reward (return), from the summed log-rewards (Eq. 5)
  MDD - Maximum Drawdown of the capital curve during the contract
  AS  - Annualized Sortino ratio, Eq. (6): (E[Reward] - Rf) / D(Reward < 0),
        D = square root of the downside semi-variance
"""

import numpy as np

from config import RISK_FREE_RATE


def annualized_return(log_rewards, steps_per_year: float) -> float:
    r = np.asarray(log_rewards, dtype=float)
    if len(r) == 0:
        return 0.0
    return float(np.exp(r.sum() * steps_per_year / len(r)) - 1.0)


def max_drawdown(capital_curve) -> float:
    c = np.asarray(capital_curve, dtype=float)
    if len(c) == 0:
        return 0.0
    peak = np.maximum.accumulate(c)
    return float(np.max((peak - c) / np.maximum(peak, 1e-8)))


def sortino_ratio(log_rewards, steps_per_year: float, rf: float = RISK_FREE_RATE) -> float:
    r = np.asarray(log_rewards, dtype=float)
    if len(r) == 0:
        return 0.0
    mean_annual = r.mean() * steps_per_year
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(steps_per_year)
    return float((mean_annual - rf) / max(downside, 1e-8))


def summarize_run(log_rewards, capital_curve, steps_per_year: float) -> dict:
    return {"AR": annualized_return(log_rewards, steps_per_year),
            "MDD": max_drawdown(capital_curve),
            "AS": sortino_ratio(log_rewards, steps_per_year)}
