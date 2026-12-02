"""
Multi-agent Deep Q-learning (Algorithm 2, DQN) and Double Deep Q-learning
(Algorithm 3, DDQN) with experience replay.

State (Section 3.2): sliding window (SW x N_F) of robust-scaled market features
plus the two control variables Position and Inventory, appended as two extra
input channels at every time step of the window -> GRU input (SW, N_F + 2).
Inventory is fed as its margin share of capital (|I| * MR * Pr * CS / Capital,
signed), so that it is on the same scale as the other inputs.

Action: one of 9 discrete trading signals; infeasible actions (|Po + A| > 1)
are masked (pre-order checking, Table 3).
"""

import numpy as np
import torch

from config import ACTIONS, DQNConfig
from networks import QFunctionSet
from simulator import FuturesMarketSimulator

N_ACT = len(ACTIONS)


class ReplayMemory:
    """Experience Replay Memory (ERM): FIFO of (s, a, r, s', feasible(s'), done)."""

    def __init__(self, capacity: int, state_shape):
        self.cap = capacity
        self.s = np.zeros((capacity, *state_shape), np.float32)
        self.s2 = np.zeros((capacity, *state_shape), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.m2 = np.zeros((capacity, N_ACT), bool)
        self.d = np.zeros(capacity, np.float32)
        self.n, self.ptr = 0, 0

    def add(self, s, a_idx, r, s2, mask2, done):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.m2[i], self.d[i] = s, a_idx, r, s2, mask2, done
        self.ptr = (self.ptr + 1) % self.cap        # oldest experience is overwritten (line 10)
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.choice(self.n, size=min(batch_size, self.n), replace=False)
        return (torch.from_numpy(self.s[idx]), torch.from_numpy(self.a[idx]), torch.from_numpy(self.r[idx]),
                torch.from_numpy(self.s2[idx]), torch.from_numpy(self.m2[idx]), torch.from_numpy(self.d[idx]))

    def __len__(self):
        return self.n


def _group_by_action(S, a_idx):
    return [S[a_idx == k] for k in range(N_ACT)]


def _q_taken(qset: QFunctionSet, S, a_idx):
    """Q(s_i, a_i) using only the network of the action actually taken."""
    groups = [torch.nonzero(a_idx == k).squeeze(1) for k in range(N_ACT)]
    n_max = max(len(g) for g in groups)
    out = torch.zeros(len(a_idx))
    if n_max == 0:
        return out
    xb = torch.zeros(N_ACT, n_max, *S.shape[1:])
    for k, g in enumerate(groups):
        xb[k, :len(g)] = S[g]
    q = qset.predict(xb)                                   # (A, n_max)
    for k, g in enumerate(groups):
        out[g] = q[k, :len(g)]
    return out


def _max_feasible(qset: QFunctionSet, S2, mask2):
    q = qset.predict(S2)                                   # (B, A)
    return q.masked_fill(~mask2, -1e9).max(dim=1).values


class MultiAgentDQN:
    def __init__(self, state_shape, cfg: DQNConfig, use_double: bool = False, seed: int = 0):
        self.cfg = cfg
        self.use_double = use_double
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        sw, n_in = state_shape
        n_f = n_in - 2
        mk = lambda s: QFunctionSet(N_ACT, n_in, sw, n_f, cfg.alpha_adam, cfg.huber_delta, s)
        self.q1 = mk(seed)
        self.q2 = mk(seed + 1000) if use_double else None
        self.memory = ReplayMemory(cfg.n_erm, state_shape)
        self.epsilon = cfg.epsilon_start
        self.eps_d = 1e-3

    # ------------------------------------------------------------- acting
    def q_values(self, s: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(s).unsqueeze(0)
        q = self.q1.predict(x)
        if self.use_double:
            q = q + self.q2.predict(x)                     # Alg. 3 line 8: argmax (Q1 + Q2)
        return q[0].numpy()

    def select_action(self, s: np.ndarray, position: float, greedy: bool = False) -> int:
        mask = FuturesMarketSimulator.feasible_mask(position)
        if not greedy and self.rng.random() < self.epsilon:     # lines 5-6
            return int(self.rng.choice(np.flatnonzero(mask)))
        q = self.q_values(s)                                    # lines 7-8
        q[~mask] = -np.inf
        return int(np.argmax(q))

    def remember(self, s, a_idx, r, s2, position2, done):
        self.memory.add(s, a_idx, r, s2, FuturesMarketSimulator.feasible_mask(position2), done)

    # ------------------------------------------------------------- learning
    def train_step(self) -> float:
        """Algorithm 2 lines 13-17 / Algorithm 3 lines 13-20."""
        c = self.cfg
        S, A, R, S2, M2, D = self.memory.sample(c.batch_size, self.rng)
        if not self.use_double:
            q_next = _max_feasible(self.q1, S2, M2)
            Y = (1 - c.alpha_bellman) * _q_taken(self.q1, S, A) + \
                c.alpha_bellman * (R + c.gamma * (1 - D) * q_next)           # Eq. (9)
            loss = self.q1.fit(_group_by_action(S, A), _group_by_action(Y, A), c.fit_minibatch, self.gen)
        else:
            coin = torch.rand(len(A), generator=self.gen) < 0.5                # line 15
            loss = 0.0
            for upd, other, sel in ((self.q1, self.q2, coin), (self.q2, self.q1, ~coin)):
                if sel.sum() == 0:
                    continue
                s, a, r, s2, m2, d = S[sel], A[sel], R[sel], S2[sel], M2[sel], D[sel]
                q_next = _max_feasible(other, s2, m2)                           # bootstrap with the OTHER set
                Y = (1 - c.alpha_bellman) * _q_taken(upd, s, a) + \
                    c.alpha_bellman * (r + c.gamma * (1 - d) * q_next)          # lines 16 / 18
                loss += upd.fit(_group_by_action(s, a), _group_by_action(Y, a), c.fit_minibatch, self.gen)
        self.epsilon = max(c.epsilon_end, self.epsilon - self.eps_d)           # line 20
        return float(loss)

    # ------------------------------------------------------------- io
    def state_dict(self):
        d = {"q1": self.q1.model.state_dict(), "epsilon": self.epsilon}
        if self.use_double:
            d["q2"] = self.q2.model.state_dict()
        return d

    def load_state_dict(self, d):
        self.q1.model.load_state_dict(d["q1"])
        if self.use_double:
            self.q2.model.load_state_dict(d["q2"])
        self.epsilon = d.get("epsilon", 0.0)
