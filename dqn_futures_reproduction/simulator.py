"""
Futures market simulator - Algorithm 1 (Appendix 1) and Eq. (1)-(7).

Implemented by the *intent* of Algorithm 1 rather than a literal copy, because
the printed pseudocode contains bugs that destroy capital when copied verbatim
(verified numerically, see README "Algorithm 1 errata"):
  * lines 10 and 24: Next_Cash <- CC + (Next_Margin - CM) - ...  -> when a position
    is reduced the released margin is SUBTRACTED from cash. Correct: CC - (Next_Margin - CM).
  * line 36: Margin_Change = (target - I) * sign(I) * ...  -> zero margin when I == 0.
  * lines 45-47 (margin call): liquidating a contract does not release its margin,
    so the loop can never restore a positive cash balance.

One transition (S_t, A_t) -> S_{t+1}:
  1. execute A_t at the current price CPr: new net position Po' = Po + A (Eq. 7),
     inventory I' = contracts affordable for |Po'| of capital (line 2),
     transaction cost |I' - I| * TC, margin M = |I'| * CS * CPr * MR  (Eq. 1)
  2. visit the next price NPr: payoff = I' * (NPr - CPr) * CS  (Eq. 2),
     margin re-based to NPr, cash = capital - margin  (Eq. 3-4)
  3. margin call: while cash < 0, liquidate one contract (line 46)
  4. reward = ln(Capital_{t+1} / Capital_t)  (Eq. 5)
  5. at maturity (last step of the contract) the open position is offset.
"""

from dataclasses import dataclass

import numpy as np

from config import ProblemConfig, ACTIONS


@dataclass
class SimState:
    t: int            # time step T
    position: float   # Po in [-1, 1]
    inventory: int    # I, signed number of contracts held
    cash: float       # CC
    margin: float     # CM

    @property
    def capital(self) -> float:
        return self.cash + self.margin


class FuturesMarketSimulator:
    def __init__(self, prices: np.ndarray, cfg: ProblemConfig, offset_at_maturity: bool = True):
        self.prices = np.asarray(prices, dtype=float)
        self.cfg = cfg
        self.offset_at_maturity = offset_at_maturity

    @property
    def n_steps(self) -> int:
        return len(self.prices)

    def reset(self, start_t: int) -> SimState:
        return SimState(t=start_t, position=0.0, inventory=0, cash=self.cfg.IC, margin=0.0)

    def is_terminal(self, state: SimState) -> bool:
        return state.t >= self.n_steps - 1 or state.capital <= 0

    def step(self, state: SimState, action: float):
        c = self.cfg
        CPr = self.prices[state.t]
        NPr = self.prices[state.t + 1]
        cap = state.capital
        I, CM, CC = state.inventory, state.margin, state.cash

        # ---- 1. execute action at the current price (Alg.1 lines 1-39) ----
        Po_next = float(np.clip(round(state.position + action, 2), -1.0, 1.0))
        fee = 0.0
        if action != 0.0:
            unit = c.MR * CPr * c.CS + c.TCR                     # margin + fee per contract (line 2)
            I_new = int(np.sign(Po_next) * np.floor(abs(Po_next) * cap / unit))
            fee = abs(I_new - I) * c.TCR                         # TC(t) in Eq. (3)
            I = I_new
            CM = abs(I) * c.CS * CPr * c.MR                      # Eq. (1)
            CC = cap - fee - CM                                  # released margin returns to cash

        # ---- 2. visit the next price: payoff + margin re-basing (lines 41-44) ----
        payoff = I * (NPr - CPr) * c.CS                          # Eq. (2)
        capital_next = CC + CM + payoff
        # ---- 3. margin call (lines 45-47): liquidate one contract at a time ----
        while I != 0 and capital_next - abs(I) * c.CS * NPr * c.MR < 0:
            I -= int(np.sign(I))
        t_next = state.t + 1
        # ---- 5. offset the position at maturity ----
        if self.offset_at_maturity and t_next >= self.n_steps - 1 and I != 0:
            capital_next -= abs(I) * c.TCR
            I, Po_next = 0, 0.0
        margin_next = abs(I) * c.CS * NPr * c.MR
        cash_next = capital_next - margin_next                   # Eq. (3)-(4)

        # ---- 4. reward (Eq. 5) ----
        reward = float(np.log(max(capital_next, 1e-6) / max(cap, 1e-6)))
        nxt = SimState(t=t_next, position=Po_next, inventory=I, cash=cash_next, margin=margin_next)
        return nxt, reward

    # ---- pre-order checking (Section 3.2 / Table 3) ----
    @staticmethod
    def feasible_mask(position: float, actions=ACTIONS) -> np.ndarray:
        return np.array([-1.0 - 1e-9 <= position + a <= 1.0 + 1e-9 for a in actions])

    @staticmethod
    def feasible_actions(position: float, actions=ACTIONS):
        m = FuturesMarketSimulator.feasible_mask(position, actions)
        return [a for a, ok in zip(actions, m) if ok]

    @classmethod
    def nearest_feasible_action(cls, position: float, desired: float, actions=ACTIONS) -> float:
        feas = cls.feasible_actions(position, actions)
        return min(feas, key=lambda a: abs(a - desired))
