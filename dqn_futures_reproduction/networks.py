"""
Q-value function approximators (Section 3.5, Fig. 4 and Section 4.1).

Multi-agent architecture: ONE independent GRU network per discrete action
(9 "agents"). Each network (Section 4.1):
    input GRU layer  : SW * N_F units (= 90), tanh candidate activation
    hidden GRU layer : SW * N_F / 2 units (= 45), ELU candidate activation
    output Dense     : 1 unit, linear  -> Q(s, a)
trained with Adam (lr 1e-4) and Huber loss (delta 0.002).

Implementation note: the 9 networks have completely separate parameters
(and separate Adam moment/step states), but their forward passes are
computed together with batched matrix products so that one call returns the
Q-values of all actions. This is numerically identical to running 9
independent Keras/PyTorch GRU models, just ~10x faster on CPU.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_INIT = 1e-3   # set to None-equivalent large value (e.g. 0.36 ~ Glorot) to reproduce the ablation


def _glorot(shape):
    fan_in, fan_out = shape[-2], shape[-1]
    lim = math.sqrt(6.0 / (fan_in + fan_out))
    return torch.empty(shape).uniform_(-lim, lim)


def _orthogonal(rows, cols):
    w = torch.empty(rows, cols)
    nn.init.orthogonal_(w)
    return w


class _GRULayerParams(nn.Module):
    """Parameters of one GRU layer for ONE action network (Keras-style gate layout z, r, n)."""

    def __init__(self, n_in: int, n_hidden: int):
        super().__init__()
        self.W = nn.Parameter(_glorot((n_in, 3 * n_hidden)))
        self.U = nn.Parameter(torch.cat([_orthogonal(n_hidden, n_hidden) for _ in range(3)], dim=1))
        self.b = nn.Parameter(torch.zeros(3 * n_hidden))
        self.bh = nn.Parameter(torch.zeros(3 * n_hidden))


class ActionNet(nn.Module):
    """GRU(SW*N_F, tanh) -> GRU(SW*N_F/2, ELU) -> Dense(1, linear) for one action."""

    def __init__(self, n_in: int, h1: int, h2: int):
        super().__init__()
        self.l1 = _GRULayerParams(n_in, h1)
        self.l2 = _GRULayerParams(h1, h2)
        # Q-values live on the reward scale (~1e-3 per step). A Glorot-initialised output layer
        # starts at |Q| ~ 0.1-0.3 with random gaps between actions that are 100x larger than a
        # trade's cost, and the slow Bellman update (alpha_B = 0.1) needs thousands of updates to
        # wash them out. So the output layer starts near zero (uniform +-OUT_INIT).
        self.w_out = nn.Parameter(torch.empty(h2, 1).uniform_(-OUT_INIT, OUT_INIT))
        self.b_out = nn.Parameter(torch.zeros(1))


class MultiActionGRU(nn.Module):
    def __init__(self, n_actions: int, n_in: int, sw: int, n_f: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.h1 = sw * n_f
        self.h2 = max(1, self.h1 // 2)
        self.nets = nn.ModuleList([ActionNet(n_in, self.h1, self.h2) for _ in range(n_actions)])
        self.n_actions = n_actions

    def _stack(self, getter):
        return torch.stack([getter(n) for n in self.nets])

    @staticmethod
    def _gru_layer(x, W, U, b, bh, act):
        """x: (A, B, T, n_in); W: (A, n_in, 3H); U: (A, H, 3H). Returns all hidden states (A, B, T, H)."""
        A, B, T, _ = x.shape
        H = U.shape[1]
        # input projections for all time steps at once, laid out (T, A, B, 3H)
        gx = torch.einsum("abti,aih->tabh", x, W) + b[None, :, None, :]
        bh = bh[:, None, :].expand(A, B, 3 * H)
        h = x.new_zeros(A, B, H)
        outs = []
        for t in range(T):
            gh = torch.baddbmm(bh, h, U)                # recurrent projections
            gxt = gx[t]
            zr = torch.sigmoid(gxt[..., :2 * H] + gh[..., :2 * H])
            z, r = zr[..., :H], zr[..., H:]             # update gate, reset gate
            n = act(gxt[..., 2 * H:] + r * gh[..., 2 * H:])   # candidate state
            h = n + z * (h - n)                         # = z*h + (1-z)*n
            outs.append(h)
        return torch.stack(outs, dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, n_in)  -> same input to every action network, returns (B, A)
        x: (A, B, T, n_in) -> action-specific inputs,          returns (A, B)
        """
        shared = x.dim() == 3
        if shared:
            x = x.unsqueeze(0).expand(self.n_actions, *x.shape)
        s = self._stack
        y = self._gru_layer(x, s(lambda n: n.l1.W), s(lambda n: n.l1.U), s(lambda n: n.l1.b),
                            s(lambda n: n.l1.bh), torch.tanh)
        y = self._gru_layer(y, s(lambda n: n.l2.W), s(lambda n: n.l2.U), s(lambda n: n.l2.b),
                            s(lambda n: n.l2.bh), F.elu)
        last = y[:, :, -1]                                               # (A, B, h2)
        q = torch.bmm(last, s(lambda n: n.w_out)).squeeze(-1) + s(lambda n: n.b_out)  # (A, B)
        return q.T if shared else q


class QFunctionSet:
    """A set of per-action Q networks + one Adam optimizer (per-parameter state => independent)."""

    def __init__(self, n_actions, n_in, sw, n_f, lr, huber_delta, seed):
        self.model = MultiActionGRU(n_actions, n_in, sw, n_f, seed)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.delta = huber_delta

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def fit(self, X_by_a, Y_by_a, minibatch: int, gen: torch.Generator) -> float:
        """
        One epoch of mini-batch Adam on each action network with its own (s, Y) pairs,
        like calling model_a.fit(X_a, Y_a, epochs=1, batch_size=minibatch) for every a.
        X_by_a / Y_by_a: lists (len A) of tensors (n_a, T, n_in) / (n_a,).
        """
        A = self.model.n_actions
        perms = [torch.randperm(len(y), generator=gen) if len(y) else None for y in Y_by_a]
        n_steps = max((math.ceil(len(y) / minibatch) for y in Y_by_a), default=0)
        T, n_in = next(x.shape[1:] for x in X_by_a if len(x))
        losses = []
        for k in range(n_steps):
            xb = torch.zeros(A, minibatch, T, n_in)
            yb = torch.zeros(A, minibatch)
            mb = torch.zeros(A, minibatch)
            active = []
            for a in range(A):
                if perms[a] is None:
                    continue
                idx = perms[a][k * minibatch:(k + 1) * minibatch]
                if len(idx) == 0:
                    continue
                xb[a, :len(idx)] = X_by_a[a][idx]
                yb[a, :len(idx)] = Y_by_a[a][idx]
                mb[a, :len(idx)] = 1.0
                active.append(a)
            pred = self.model(xb)
            l = F.huber_loss(pred, yb, delta=self.delta, reduction="none") * mb
            loss = (l.sum(1) / mb.sum(1).clamp(min=1)).sum()   # mean loss per network, summed
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            # networks with no sample in this mini-batch are not updated at all
            for a in range(A):
                if a not in active:
                    for p in self.model.nets[a].parameters():
                        p.grad = None
            self.opt.step()
            losses.append(loss.item() / max(1, len(active)))
        return sum(losses) / max(1, len(losses))
