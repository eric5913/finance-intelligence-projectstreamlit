"""
Aggregates saved runs (results/<tag>/*.pkl) into the paper's tables and figures:
  table5.csv  - per-contract AR / MDD / AS for DDQN, DQN, B&H, S&H, ZI, MO (mean over seeds)
  table7.csv  - action-taking patterns of DQN / DDQN
  fig5_boxplots.png, fig6_cumulative.png, fig7_drawdown.png, fig8_9_positions.png, training_curve.png

Usage: python report.py [--tag real]
"""

import argparse
import glob
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import ACTIONS, N_TRAIN
from data import load_bars, make_contracts

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"DDQN": "#1f4e9c", "DQN": "#4f9bd9", "B&H": "#2a9d55", "S&H": "#c0392b", "ZI": "#999999", "MO": "#e08a1e"}


def load_runs(d):
    runs = {}
    for algo in ["ddqn", "dqn"]:
        files = sorted(glob.glob(os.path.join(d, f"{algo}_seed*.pkl")))
        if files:
            runs[algo.upper()] = [pd.read_pickle(f) for f in files]
    bench = pd.read_pickle(os.path.join(d, "benchmarks.pkl"))
    return runs, bench


def table5(runs, bench):
    cols = {}
    for name, rs in runs.items():
        cols[name] = sum(r["metrics"][["AR", "MDD", "AS"]] for r in rs) / len(rs)
    for name, m in bench["metrics"].items():
        cols[name] = m[["AR", "MDD", "AS"]]
    t = pd.concat(cols, axis=1)
    t.loc["Average"] = t.mean()
    return t


def fmt_table(t):
    out = t.copy().astype(object)
    for c in t.columns:
        if c[1] in ("AR", "MDD"):
            out[c] = t[c].map(lambda x: f"{x:.0%}")
        else:
            out[c] = t[c].map(lambda x: f"{x:.1f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="real")
    args = ap.parse_args()
    d = os.path.join(HERE, "results", args.tag)
    cost_label = "no transaction cost" if "notc" in args.tag else "with transaction cost"
    runs, bench = load_runs(d)
    n_seeds = {k: len(v) for k, v in runs.items()}
    print("runs:", n_seeds)

    t = table5(runs, bench)
    t.to_csv(os.path.join(d, "table5.csv"))
    print(fmt_table(t).to_string())

    # Table 7: action-taking patterns (all seeds, all test contracts)
    rows = {}
    for name, rs in runs.items():
        acts = np.concatenate([c["actions"] for r in rs for c in r["curves"].values()])
        cnt = pd.Series(acts).value_counts().reindex(ACTIONS, fill_value=0)
        rows[(name, "Count")] = cnt.values
        rows[(name, "Percent")] = np.round(cnt.values / cnt.sum() * 100, 1)
    t7 = pd.DataFrame(rows, index=ACTIONS).T
    t7.to_csv(os.path.join(d, "table7.csv"))
    print(t7.to_string())

    names = list(runs) + list(bench["metrics"])
    contracts = list(bench["metrics"]["B&H"].index)

    # Fig 5: box plots over test contracts
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, m in zip(axes, ["AR", "MDD", "AS"]):
        data = [t[(n, m)].drop("Average").values for n in names]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names)
        for patch, n in zip(bp["boxes"], names):
            patch.set_facecolor(COLORS[n])
            patch.set_alpha(0.75)
        ax.set_title(m)
        ax.axhline(0, color="k", lw=0.5)
        if m == "AS":
            ax.set_ylim(max(-25, min(min(x) for x in data) - 1), None)
    fig.suptitle("Fig. 5 analogue - test contracts 26-32")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig5_boxplots.png"), dpi=150)

    # Fig 6 / 7: serial placement of test contracts, cumulative return and drawdown (seed 0)
    fig6, ax6 = plt.subplots(figsize=(10, 4))
    fig7, ax7 = plt.subplots(figsize=(10, 3.2))
    for n in names:
        src = runs[n][0]["curves"] if n in runs else bench["curves"][n]
        lr = np.concatenate([src[c]["log_r"] for c in contracts])
        cum = np.exp(np.cumsum(lr))
        ax6.plot(cum - 1, label=n, color=COLORS[n], lw=1.6 if n in runs else 1.0)
        peak = np.maximum.accumulate(cum)
        ax7.plot(-(peak - cum) / peak, label=n, color=COLORS[n], lw=1.0)
    ax6.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax6.axhline(0, color="k", lw=0.5)
    ax6.set_ylabel("cumulative return")
    ax6.set_xlabel("30-min steps (contracts 26-32 placed serially)")
    ax6.legend(ncol=6, fontsize=8)
    ax6.set_title(f"Fig. 6 analogue - cumulative return ({cost_label})")
    fig6.tight_layout()
    fig6.savefig(os.path.join(d, "fig6_cumulative.png"), dpi=150)
    ax7.set_ylabel("drawdown")
    ax7.legend(ncol=6, fontsize=8)
    ax7.set_title("Fig. 7 analogue - drawdown")
    fig7.tight_layout()
    fig7.savefig(os.path.join(d, "fig7_drawdown.png"), dpi=150)

    # Fig 8 / 9: positions over price for contract 31
    bars = load_bars()
    cts = make_contracts(bars)
    c31 = cts[30]
    algos = [n for n in ["DQN", "DDQN"] if n in runs]
    fig, axes = plt.subplots(len(algos), 1, figsize=(11, 3.2 * len(algos)), sharex=True, squeeze=False)
    for ax, n in zip(axes[:, 0], algos):
        pos = runs[n][0]["curves"]["Contract 31"]["position"]
        x = np.arange(len(pos))
        ax.fill_between(x, 0, pos, where=pos > 0, color="#3b6fd6", alpha=0.5, step="post", label="long")
        ax.fill_between(x, 0, pos, where=pos < 0, color="#d63b3b", alpha=0.5, step="post", label="short")
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(f"{n} position")
        ax2 = ax.twinx()
        ax2.plot(x, c31["prices"][c31["prices"].shape[0] - len(pos) - 1:-1], color="k", lw=0.8)
        ax2.set_ylabel("XAU/USD")
        ax.legend(loc="upper left", fontsize=8)
    axes[0, 0].set_title(f"Fig. 8/9 analogue - contract 31 ({c31['start'].date()} .. {c31['end'].date()})")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig8_9_positions.png"), dpi=150)

    # training curve
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for n, rs in runs.items():
        for k, r in enumerate(rs):
            h = pd.DataFrame(r["history"])
            ax.plot(h["episode"], h["mean_log_return"], marker="o", color=COLORS[n], alpha=0.8,
                    label=n if k == 0 else None)
    ax.set_xlabel("training episode")
    ax.set_ylabel("mean log-return per train contract")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(d, "training_curve.png"), dpi=150)
    print("saved to", d)


if __name__ == "__main__":
    main()
