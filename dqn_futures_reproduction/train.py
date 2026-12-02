"""
End-to-end reproduction of Massahi & Mahootchi (2024), ESWA 237, 121711.

  1. load 30-min gold data and cut it into 32 contracts (Section 3.1)
  2. compute + robust-scale the 9 market features (Table 2)
  3. train multi-agent GRU DQN / DDQN (Algorithms 2, 3) in the futures simulator (Algorithm 1)
  4. evaluate on the 7 out-of-sample contracts vs. B&H, S&H, ZI, MO (Table 5 / Table 6)

Examples
  python train.py --quick                          # ~2 min smoke test
  python train.py --algo ddqn --seed 0             # one full training run (~40-60 min on a laptop CPU)
  python train.py --algo dqn  --seed 0 --no_tc     # Table 6 setting (no transaction cost)
  python report.py                                 # aggregate saved runs -> tables & figures
"""

import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch

from config import ProblemConfig, DQNConfig, ACTIONS, N_TRAIN
from data import load_bars, synthetic_bars, make_contracts, scale_contract_features, bars_per_year
from simulator import FuturesMarketSimulator
from agent import MultiAgentDQN
from benchmarks import buy_and_hold, zero_intelligence, momentum
from metrics import summarize_run

HERE = os.path.dirname(os.path.abspath(__file__))


def build_state(X, t, sw, sim_state, price, cfg: ProblemConfig):
    """(SW, N_F + 2): feature window ending at t + [Position, Inventory-share] channels."""
    win = X[t - sw + 1:t + 1]
    inv_share = sim_state.inventory * cfg.MR * price * cfg.CS / max(sim_state.capital, 1e-8)
    ctrl = np.tile(np.array([sim_state.position, inv_share], np.float32), (sw, 1))
    return np.concatenate([win, ctrl], axis=1).astype(np.float32)


def run_episode(agent, contract, pcfg, dcfg, mode, counter):
    """mode: 'prefill' (random exploration, no training), 'train', 'eval' (greedy)."""
    sim = FuturesMarketSimulator(contract["prices"], pcfg)
    X, sw = contract["X"], pcfg.SW
    st = sim.reset(sw - 1)                                         # Alg. 2 lines 2-3
    s = build_state(X, st.t, sw, st, sim.prices[st.t], pcfg)
    log_r, caps, acts, pos = [], [st.capital], [], []
    while not sim.is_terminal(st):                                 # line 4
        if mode == "prefill":
            a_idx = int(agent.rng.choice(np.flatnonzero(FuturesMarketSimulator.feasible_mask(st.position))))
        else:
            a_idx = agent.select_action(s, st.position, greedy=(mode == "eval"))
        a = ACTIONS[a_idx]
        st2, r = sim.step(st, a)                                   # line 9
        done = sim.is_terminal(st2)
        s2 = build_state(X, st2.t, sw, st2, sim.prices[st2.t], pcfg)
        if mode != "eval":
            agent.remember(s, a_idx, r, s2, st2.position, float(done))   # line 10
        if mode == "train":
            counter["steps"] += 1
            if counter["steps"] % dcfg.train_interval == 0:       # line 12
                counter["losses"].append(agent.train_step())
        log_r.append(r)
        caps.append(st2.capital)
        acts.append(a)
        pos.append(st2.position)
        st, s = st2, s2
    return np.array(log_r), np.array(caps), np.array(acts), np.array(pos)


def train(agent, contracts, pcfg, dcfg, n_episodes, log):
    train_c = contracts[:N_TRAIN]
    steps_per_ep = sum(len(c["prices"]) - pcfg.SW for c in train_c)
    total_updates = n_episodes * steps_per_ep // dcfg.train_interval
    agent.eps_d = (dcfg.epsilon_start - dcfg.epsilon_end) / max(1, dcfg.explore_fraction * total_updates)
    log(f"  steps/episode={steps_per_ep}, total updates={total_updates}, eps_d={agent.eps_d:.2e}")

    counter = {"steps": 0, "losses": []}
    # Initiate: fill the ERM by exploring the environment without evaluation
    i = 0
    while len(agent.memory) < dcfg.n_erm:
        run_episode(agent, train_c[i % len(train_c)], pcfg, dcfg, "prefill", counter)
        i += 1
    history = []
    for ep in range(n_episodes):                                   # Alg. 2 line 1
        t0 = time.time()
        ep_ret = []
        for c in train_c:
            lr, caps, _, _ = run_episode(agent, c, pcfg, dcfg, "train", counter)
            ep_ret.append(lr.sum())
        loss = float(np.mean(counter["losses"][-50:])) if counter["losses"] else float("nan")
        history.append({"episode": ep + 1, "mean_log_return": float(np.mean(ep_ret)),
                        "epsilon": agent.epsilon, "loss": loss})
        log(f"  episode {ep + 1}/{n_episodes}: mean contract log-return={np.mean(ep_ret):+.3f} "
            f"eps={agent.epsilon:.3f} loss={loss:.2e} ({time.time() - t0:.0f}s)")
    return history


def evaluate_agent(agent, contracts, pcfg, dcfg, spy):
    rows, curves = [], {}
    for c in contracts[N_TRAIN:]:
        lr, caps, acts, pos = run_episode(agent, c, pcfg, dcfg, "eval", None)
        m = summarize_run(lr, caps, spy)
        m["contract"] = c["name"]
        rows.append(m)
        curves[c["name"]] = {"log_r": lr, "capital": caps, "actions": acts, "position": pos}
    return pd.DataFrame(rows).set_index("contract"), curves


def evaluate_benchmarks(contracts, pcfg, spy, seed=0):
    rng = random.Random(seed)
    out, curves = {k: [] for k in ["B&H", "S&H", "ZI", "MO"]}, {}
    for c in contracts[N_TRAIN:]:
        sim = FuturesMarketSimulator(c["prices"], pcfg)
        st = pcfg.SW - 1
        for name, fn in [("B&H", lambda: buy_and_hold(sim, st)),
                         ("S&H", lambda: buy_and_hold(sim, st, short=True)),
                         ("ZI", lambda: zero_intelligence(sim, st, rng)),
                         ("MO", lambda: momentum(sim, st))]:
            lr, caps, acts = fn()
            m = summarize_run(lr, caps, spy)
            m["contract"] = c["name"]
            out[name].append(m)
            curves.setdefault(name, {})[c["name"]] = {"log_r": lr, "capital": caps}
    return {k: pd.DataFrame(v).set_index("contract") for k, v in out.items()}, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dqn", "ddqn", "both"], default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--data", choices=["real", "synthetic"], default="real")
    ap.add_argument("--no_tc", action="store_true", help="Table 6 setting: transaction cost = 0")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    np.random.seed(args.seed)
    random.seed(args.seed)
    pcfg, dcfg = ProblemConfig(), DQNConfig()
    if args.no_tc:
        pcfg.TCR = 0.0
    bars = load_bars() if args.data == "real" else synthetic_bars()
    if args.quick:
        bars = bars.iloc[-32 * 150:]
        dcfg.n_erm, dcfg.batch_size, dcfg.train_interval = 500, 128, 25
        args.episodes = 1
    spy = bars_per_year(bars)
    contracts = make_contracts(bars)
    scale_contract_features(contracts)

    tag = f"{args.data}{'_notc' if args.no_tc else ''}{'_quick' if args.quick else ''}"
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, f"log_{args.algo}_seed{args.seed}.txt"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"data={args.data} bars={len(bars)} ({bars.index[0]} .. {bars.index[-1]}), bars/year={spy:.0f}")
    log(f"train: {contracts[0]['start'].date()} .. {contracts[N_TRAIN - 1]['end'].date()} | "
        f"test: {contracts[N_TRAIN]['start'].date()} .. {contracts[-1]['end'].date()}")

    bench_path = os.path.join(out_dir, "benchmarks.pkl")
    if not os.path.exists(bench_path):
        bench, bcurves = evaluate_benchmarks(contracts, pcfg, spy)
        pd.to_pickle({"metrics": bench, "curves": bcurves}, bench_path)
        for k, v in bench.items():
            log(f"{k:4s} avg AR={v['AR'].mean():+.1%} MDD={v['MDD'].mean():.1%} AS={v['AS'].mean():+.2f}")

    state_shape = (pcfg.SW, pcfg.N_F + 2)
    algos = ["dqn", "ddqn"] if args.algo == "both" else [args.algo]
    for algo in algos:
        log(f"\n=== {algo.upper()} seed={args.seed} episodes={args.episodes} ===")
        t0 = time.time()
        agent = MultiAgentDQN(state_shape, dcfg, use_double=(algo == "ddqn"), seed=args.seed)
        hist = train(agent, contracts, pcfg, dcfg, args.episodes, log)
        res, curves = evaluate_agent(agent, contracts, pcfg, dcfg, spy)
        log(res.to_string(float_format=lambda x: f"{x:.3f}"))
        log(f"{algo.upper()} avg AR={res['AR'].mean():+.1%} MDD={res['MDD'].mean():.1%} "
            f"AS={res['AS'].mean():+.2f}  (train time {time.time() - t0:.0f}s)")
        pd.to_pickle({"metrics": res, "curves": curves, "history": hist},
                     os.path.join(out_dir, f"{algo}_seed{args.seed}.pkl"))
        torch.save(agent.state_dict(), os.path.join(out_dir, f"{algo}_seed{args.seed}.pt"))


if __name__ == "__main__":
    main()
