"""
Benchmark strategies (Section 4.2):
  B&H - full long at the start, hold, offset at maturity
  S&H - full short at the start, hold, offset at maturity
  ZI  - zero-intelligence: uniformly random feasible action each step
  MO  - momentum: go long (short) after a predetermined increase (decrease) in the previous period
All strategies run in the same simulator (same costs, same forced offset at maturity).
"""

import random

import numpy as np

from config import ACTIONS
from simulator import FuturesMarketSimulator


def _run(sim, start_t, policy):
    state = sim.reset(start_t)
    log_r, caps, acts = [], [state.capital], []
    while not sim.is_terminal(state):
        a = policy(state)
        state, r = sim.step(state, a)
        log_r.append(r)
        caps.append(state.capital)
        acts.append(a)
    return np.array(log_r), np.array(caps), np.array(acts)


def buy_and_hold(sim, start_t, short=False):
    target = -1.0 if short else 1.0
    return _run(sim, start_t, lambda s: target - s.position)


def zero_intelligence(sim, start_t, rng: random.Random):
    return _run(sim, start_t, lambda s: rng.choice(FuturesMarketSimulator.feasible_actions(s.position)))


def momentum(sim, start_t, lookback: int = 1, threshold: float = 0.001):
    """Previous-period (30-min) return above +0.1% -> full long, below -0.1% -> full short, else hold."""
    p = sim.prices

    def policy(s):
        t = s.t
        past = (p[t] - p[t - lookback]) / p[t - lookback] if t >= lookback else 0.0
        if past > threshold:
            desired = 1.0
        elif past < -threshold:
            desired = -1.0
        else:
            return 0.0
        return FuturesMarketSimulator.nearest_feasible_action(s.position, desired - s.position, ACTIONS)

    return _run(sim, start_t, policy)
