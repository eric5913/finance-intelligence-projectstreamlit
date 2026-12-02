"""
Inference: reproduce the out-of-sample results (test contracts 26-32) from the
SAVED network weights only - no training - and write an HTML report focused on
data analysis and trading-behaviour analysis.

    python inference.py                      # results/real/*.pt  -> results/real/inference_report.html
    python inference.py --tag real_notc      # transaction-cost-free runs (Table 6 setting)
    python inference.py --runs dqn_seed0     # only one network (faster)

HTML report sections (everything is recomputed on the machine that runs this script):
  1. Data analysis      - price path & train/test split, per-contract return/volatility,
                          30-min return distribution & autocorrelation, feature ranges train vs test
  2. Reproduction       - load saved weights (*.pt) -> greedy inference on contracts 26-32
                          -> compare with the numbers saved at training time (*.pkl / table5.csv)
  3. Results            - Table 5 (AR / MDD / Sortino) and cumulative return / drawdown
  4. Trading behaviour  - action distribution vs paper Table 7, long/short/flat shares, trades per day,
                          holding period, directional hit rate, reaction to the previous bar, positions
Only numpy, pandas, scikit-learn, matplotlib and torch are needed (requirements.txt).
"""

import argparse
import base64
import datetime as dt
import glob
import hashlib
import html
import inspect
import io
import os
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import sklearn
import torch

from config import ProblemConfig, DQNConfig, ACTIONS, N_TRAIN
from data import load_bars, synthetic_bars, make_contracts, scale_contract_features, bars_per_year
from features import FEATURE_COLUMNS
from agent import MultiAgentDQN
from train import evaluate_agent, evaluate_benchmarks

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"DDQN": "#1f4e9c", "DQN": "#4f9bd9", "B&H": "#2a9d55", "S&H": "#c0392b", "ZI": "#999999", "MO": "#e08a1e"}
METRICS = ["AR", "MDD", "AS"]
TOL = 1e-6
PAPER_HOLD = {"DQN": 79.1, "DDQN": 73.7}          # paper Table 7: share of action 0 (hold), %
FEATURE_DESC = {"LR": "직전 30분 로그수익률", "MA": "이동평균(10)", "RSI": "RSI(14)", "SAR": "Parabolic SAR",
                "CCI": "CCI(20)", "ATR": "ATR(14)", "BAP": "최우선 매도호가", "BBP": "최우선 매수호가",
                "OBI": "호가 불균형(상승/하락 틱)"}


# ----------------------------------------------------------------------------- helpers
class Report:
    def __init__(self):
        self.sections, self.log_lines = [], []

    def log(self, msg=""):
        print(msg, flush=True)
        self.log_lines.append(msg)

    def section(self, title, body_html):
        self.sections.append((title, body_html))


def esc(x):
    return html.escape(str(x))


def code_block(src, caption=None):
    cap = f'<div class="cap">{esc(caption)}</div>' if caption else ""
    return f'{cap}<pre class="code">{esc(src.rstrip())}</pre>'


def fig_html(fig, alt):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return f'<img alt="{esc(alt)}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode("ascii")}">'


def df_html(df, fmt=None, default="{:.3f}"):
    """fmt: {column(last level) -> format string or callable}."""
    fmt = fmt or {}
    out = df.copy().astype(object)
    for c in df.columns:
        key = c[-1] if isinstance(c, tuple) else c
        f = fmt.get(key, default if pd.api.types.is_float_dtype(df[c]) else None)
        if f is not None:
            out[c] = df[c].map(lambda v, f=f: "–" if pd.isna(v) else (f(v) if callable(f) else f.format(v)))
    return out.to_html(classes="tbl", border=0, escape=False, index_names=False)


PCT = "{:.1%}"
SPCT = "{:+.1%}"


def badge(ok, yes="일치", no="차이 있음"):
    return f'<span class="badge {"ok" if ok else "warn"}">{yes if ok else no}</span>'


def callout(text):
    return f'<div class="callout">{text}</div>'


def sha12(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def try_read_pickle(path):
    """Saved *.pkl may not unpickle under a different pandas/numpy major version -> (obj, error)."""
    if not os.path.exists(path):
        return None, "file not found"
    try:
        return pd.read_pickle(path), None
    except Exception as e:                      # noqa: BLE001 - any version mismatch
        return None, f"{type(e).__name__} - pandas/numpy version differs from training"


def load_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                           # torch < 1.13 has no weights_only
        return torch.load(path, map_location="cpu")


def settings_from_tag(tag):
    """Re-create exactly the settings train.py used for this results folder."""
    pcfg, dcfg = ProblemConfig(), DQNConfig()
    if "notc" in tag:
        pcfg.TCR = 0.0
    bars = synthetic_bars() if tag.startswith("synthetic") else load_bars()
    if "quick" in tag:
        bars = bars.iloc[-32 * 150:]
        dcfg.n_erm, dcfg.batch_size, dcfg.train_interval = 500, 128, 25
    return pcfg, dcfg, bars


def acf(x, nlags):
    x = np.asarray(x, float) - np.mean(x)
    d = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / d for k in range(1, nlags + 1)])


def step_returns(contract, n, sw):
    """30-min log return over which position[i] is held: price[sw-1+i] -> price[sw+i]."""
    p = contract["prices"]
    return np.diff(np.log(p[sw - 1:]))[:n]


def run_lengths(sign):
    """lengths of consecutive runs of the same non-zero sign."""
    out, cur, last = [], 0, 0
    for s in sign:
        if s != 0 and s == last:
            cur += 1
        else:
            if last != 0 and cur:
                out.append(cur)
            cur, last = (1, s) if s != 0 else (0, 0)
    if last != 0 and cur:
        out.append(cur)
    return out


# ----------------------------------------------------------------------------- 1. data analysis
def data_analysis(rep, bars, contracts, pcfg, spy):
    test = contracts[N_TRAIN:]
    close = bars["close"]
    lr = np.log(close).diff().dropna()
    bars_per_day = float(bars.groupby(bars.index.date).size().median())

    # price path with train / test split
    fig, ax = plt.subplots(figsize=(10, 3.4))
    wk = close.resample("W").last().dropna()
    ax.plot(wk.index, wk.values, color="#14255e", lw=1.2)
    ax.axvspan(test[0]["start"], test[-1]["end"], color="#e08a1e", alpha=0.15, label="test (contracts 26-32)")
    for c in contracts[1:]:
        ax.axvline(c["start"], color="#bbbbbb", lw=0.4)
    ax.set_ylabel("price (USD/oz)")
    ax.set_title("Weekly close with the 32 contract cuts (grey) - train 1-25 / test 26-32")
    ax.legend(loc="upper left", fontsize=8)
    fig_price = fig_html(fig, "price")

    # per-contract return and volatility
    rows = []
    for k, c in enumerate(contracts):
        r = np.diff(np.log(c["prices"]))
        rows.append({"contract": k + 1, "set": "test" if k >= N_TRAIN else "train",
                     "start": c["start"].strftime("%Y-%m-%d"), "end": c["end"].strftime("%Y-%m-%d"),
                     "return": c["prices"][-1] / c["prices"][0] - 1, "ann. vol": r.std() * np.sqrt(spy),
                     "max drawdown": float(np.max(1 - c["prices"] / np.maximum.accumulate(c["prices"])))})
    ct = pd.DataFrame(rows).set_index("contract")
    fig, ax = plt.subplots(figsize=(10, 3.0))
    col = ["#e08a1e" if s == "test" else "#8aa1c9" for s in ct["set"]]
    ax.bar(ct.index, ct["return"], color=col)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.axhline(0, color="k", lw=0.5)
    ax2 = ax.twinx()
    ax2.plot(ct.index, ct["ann. vol"], color="k", marker=".", lw=0.8)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.set_ylabel("annualised vol (line)")
    ax.set_ylabel("contract return (bars)")
    ax.set_xlabel("contract (blue = train, orange = test)")
    ax.set_title("Buy-and-hold return and volatility of each contract")
    fig_ct = fig_html(fig, "contracts")
    tr, te = ct[ct["set"] == "train"], ct[ct["set"] == "test"]
    n_up_te = int((te["return"] > 0).sum())

    # 30-min return distribution + autocorrelation
    a = acf(lr.values, 20)
    band = 1.96 / np.sqrt(len(lr))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2))
    lim = np.quantile(np.abs(lr), 0.995)
    ax1.hist(lr.clip(-lim, lim), bins=120, density=True, color="#8aa1c9")
    xs = np.linspace(-lim, lim, 300)
    ax1.plot(xs, np.exp(-0.5 * (xs / lr.std()) ** 2) / (lr.std() * np.sqrt(2 * np.pi)), color="#c0392b", lw=1,
             label="normal, same std")
    ax1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    ax1.set_title("30-min log return distribution")
    ax1.legend(fontsize=8)
    ax2.bar(range(1, 21), a, color=["#c0392b" if abs(v) > band else "#8aa1c9" for v in a])
    ax2.axhspan(-band, band, color="#999999", alpha=0.2, label="95% band")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("lag (30-min bars)")
    ax2.set_title("Autocorrelation of 30-min returns")
    ax2.legend(fontsize=8)
    fig_ret = fig_html(fig, "returns")
    s = pd.Series(lr.values)
    n_out = int((np.abs(a) > band).sum())
    cost_frac = pcfg.TCR / (pcfg.CS * float(close.median()))
    med_abs = float(np.median(np.abs(lr)))
    stats = pd.DataFrame({"value": [len(lr), lr.mean(), lr.std(), s.skew(), s.kurt(), a[0], int((np.abs(a) > band).sum()),
                                    med_abs, cost_frac]},
                         index=["30-min returns (n)", "mean", "std", "skewness", "excess kurtosis", "lag-1 autocorr",
                                "lags 1-20 outside 95% band", "median |return|", "fee per contract / notional"])
    stats_fmt = ["{:,.0f}", "{:+.5%}", "{:.4%}", "{:+.2f}", "{:.1f}", "{:+.4f}", "{:.0f} / 20", "{:.4%}", "{:.4%}"]
    stats["value"] = [f.format(v) for f, v in zip(stats_fmt, stats["value"])]

    # feature ranges train vs test
    ftr = pd.concat([c["features"] for c in contracts[:N_TRAIN]])
    fte = pd.concat([c["features"] for c in test])
    xte = np.concatenate([c["X"] for c in test])
    frows = []
    for j, f in enumerate(FEATURE_COLUMNS):
        lo, hi = ftr[f].quantile([0.01, 0.99])
        frows.append({"feature": f, "description": FEATURE_DESC.get(f, ""),
                      "train median": ftr[f].median(), "test median": fte[f].median(),
                      "test median (scaled)": float(np.median(xte[:, j])),
                      "test outside train 1-99%": float(((fte[f] < lo) | (fte[f] > hi)).mean())})
    ft = pd.DataFrame(frows).set_index("feature")
    worst = ft["test outside train 1-99%"].idxmax()

    rep.section("1. 데이터 분석", (
        f"<p>제출 폴더의 <code>data/xauusd_30min_2013_2018.csv.gz</code>: XAU/USD 30분 봉 <b>{len(bars):,}개</b> "
        f"({bars.index[0]:%Y-%m-%d} ~ {bars.index[-1]:%Y-%m-%d}, 하루 약 {bars_per_day:.0f}개). "
        f"논문의 이란 금화 선물 데이터는 비공개라, 같은 기초자산·기간·주기의 금 tick 호가로 대체했습니다. "
        f"연속 시계열을 같은 길이 {len(contracts)}개 '계약'으로 잘라 1–{N_TRAIN}은 학습, "
        f"{N_TRAIN + 1}–{len(contracts)}은 테스트로 씁니다.</p>" + fig_price
        + "<h3>1-1. 계약별 수익률과 변동성</h3>" + fig_ct
        + callout(f"테스트 7개 계약 중 가격이 오른 계약은 <b>{n_up_te}개</b>, 계약 수익률 범위 "
                  f"{te['return'].min():+.1%} ~ {te['return'].max():+.1%}. 연율 변동성 평균은 학습 "
                  f"{tr['ann. vol'].mean():.1%}, 테스트 {te['ann. vol'].mean():.1%}입니다. "
                  f"테스트 구간에 뚜렷한 한 방향 추세가 없으면 방향을 맞혀야 수익이 나는 전략에 불리합니다.")
        + "<details><summary>32개 계약 표 펼치기</summary>"
        + df_html(ct, {"return": SPCT, "ann. vol": PCT, "max drawdown": PCT}) + "</details>"
        + "<h3>1-2. 30분 수익률의 분포와 자기상관</h3>" + fig_ret
        + "<div class='two'>" + stats.to_html(classes="tbl", border=0, header=False)
        + callout(f"1차 자기상관 <b>{a[0]:+.4f}</b> (95% 신뢰대 ±{band:.4f}). 1–20 시차 중 신뢰대를 벗어난 것은 "
                  f"{n_out}개이고, 가장 큰 |자기상관|은 {np.abs(a).max():.4f}입니다. "
                  + ("과거 30분 수익률만으로 다음 30분을 맞히기는 어려운, 효율적인 시장에 가깝습니다."
                     if n_out <= 1 else "일부 시차에 통계적으로 유의한 자기상관이 있지만 크기는 작습니다.")
                  + f"<br>계약당 거래비용은 명목가치의 {cost_frac:.4%}로, "
                  f"30분 |수익률| 중앙값 {med_abs:.4%}의 약 {cost_frac / med_abs:.0%}입니다. "
                  f"포지션을 자주 바꿀수록 이 비용이 쌓입니다.") + "</div>"
        + "<h3>1-3. 입력 피처: 학습 vs 테스트 범위</h3>"
        + "<p>RobustScaler(10–90% 분위)는 학습 계약에만 fit 했습니다. 스케일 후 값이 0 근처면 학습 때와 비슷한 "
          "범위, 절댓값이 크면 네트워크가 학습 때 거의 못 본 입력입니다.</p>"
        + df_html(ft, {"train median": "{:,.4g}", "test median": "{:,.4g}", "test median (scaled)": "{:+.2f}",
                       "test outside train 1-99%": PCT})
        + callout(f"학습 구간의 1–99% 범위를 가장 많이 벗어난 피처는 <b>{worst}</b> "
                  f"({ft.loc[worst, 'test outside train 1-99%']:.1%})입니다. 가격 수준 피처(MA, SAR, BAP, BBP)는 "
                  f"테스트 기간의 가격대가 학습 기간과 다르면 범위를 벗어나기 쉽습니다.")))
    rep.log(f"[1/4] data: {len(bars)} bars, lag-1 autocorr {a[0]:+.4f}, test up-contracts {n_up_te}/7")
    return bars_per_day


# ----------------------------------------------------------------------------- 2. reproduction
def reproduce(rep, rdir, runs, contracts, pcfg, dcfg, spy, env):
    pts = sorted(glob.glob(os.path.join(rdir, "*_seed*.pt")))
    names = [os.path.splitext(os.path.basename(p))[0] for p in pts]
    if runs:
        keep = [(p, n) for p, n in zip(pts, names) if n in runs]
        pts, names = [p for p, _ in keep], [n for _, n in keep]
    if not pts:
        sys.exit(f"no weight files (*_seed*.pt) in {rdir}")
    state_shape = (pcfg.SW, pcfg.N_F + 2)
    results, wrows, vrows, notes = {}, [], [], []
    for p, n in zip(pts, names):
        algo, seed = n.split("_seed")
        agent = MultiAgentDQN(state_shape, dcfg, use_double=(algo == "ddqn"), seed=int(seed))
        agent.load_state_dict(load_weights(p))
        agent.epsilon = 0.0
        t0 = time.time()
        res, curves = evaluate_agent(agent, contracts, pcfg, dcfg, spy)
        sec = time.time() - t0
        results[n] = (algo.upper(), int(seed), res, curves)
        wrows.append({"run": n, "weights": os.path.basename(p), "size (KB)": os.path.getsize(p) / 1024,
                      "sha256 (12)": sha12(p), "inference (s)": sec})
        rep.log(f"[2/4] {n}: loaded {os.path.basename(p)}, inference {sec:.1f}s, avg AR={res['AR'].mean():+.1%}")
        ref, err = try_read_pickle(os.path.join(rdir, f"{n}.pkl"))
        if ref is None:
            notes.append(f"{n}.pkl 을 읽을 수 없음 ({err}) → table5.csv 평균과 비교")
            continue
        d = (res[METRICS] - ref["metrics"].loc[res.index, METRICS]).abs().max()
        a_new = np.concatenate([curves[c]["actions"] for c in res.index])
        a_ref = np.concatenate([np.asarray(ref["curves"][c]["actions"]) for c in res.index])
        agree = float((a_new == a_ref).mean()) if len(a_new) == len(a_ref) else float("nan")
        ok = bool((d < TOL).all()) and agree == 1.0
        vrows.append({"check": f"{n}.pkl (contract metrics + actions)", "max |Δ metric|": float(d.max()),
                      "same action": agree, "result": ok})
        rep.log(f"[2/4] {n}: max|d metric|={d.max():.2e}, same actions={agree:.2%} -> {'MATCH' if ok else 'DIFF'}")

    bench, bcurves = evaluate_benchmarks(contracts, pcfg, spy)
    bref, berr = try_read_pickle(os.path.join(rdir, "benchmarks.pkl"))
    if bref is not None:
        d = max(float((m[METRICS] - bref["metrics"][k].loc[m.index, METRICS]).abs().max().max()) for k, m in bench.items())
        vrows.append({"check": "benchmarks.pkl (B&H, S&H, ZI, MO)", "max |Δ metric|": d, "same action": np.nan,
                      "result": d < TOL})
    else:
        notes.append(f"benchmarks.pkl: {berr}")

    algo_names = [a for a in ["DDQN", "DQN"] if any(v[0] == a for v in results.values())]
    cols = {a: sum(v[2][METRICS] for v in results.values() if v[0] == a)
            / sum(v[0] == a for v in results.values()) for a in algo_names}
    cols.update({k: m[METRICS] for k, m in bench.items()})
    t5 = pd.concat(cols, axis=1)
    t5.loc["Average"] = t5.mean()
    t5.to_csv(os.path.join(rdir, "inference_table5.csv"))
    ref_csv = os.path.join(rdir, "table5.csv")
    if os.path.exists(ref_csv) and not runs:
        t5_ref = pd.read_csv(ref_csv, header=[0, 1], index_col=0)
        common = [c for c in t5.columns if c in t5_ref.columns]
        d = float((t5[common] - t5_ref.loc[t5.index, common]).abs().max().max())
        vrows.append({"check": "table5.csv (seed mean, saved by report.py)", "max |Δ metric|": d,
                      "same action": np.nan, "result": d < TOL})
        rep.log(f"[2/4] table5.csv max abs diff = {d:.2e}")

    vt = pd.DataFrame(vrows).set_index("check") if vrows else pd.DataFrame()
    n_ok = int(vt["result"].sum()) if len(vt) else 0
    if len(vt):
        vt["result"] = [badge(bool(x)) for x in vt["result"]]
    src = '''for path in glob.glob("results/real/*_seed*.pt"):          # weights saved by train.py
    agent = MultiAgentDQN(state_shape, dcfg, use_double=("ddqn" in path), seed=seed)
    agent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    agent.epsilon = 0.0                                        # greedy policy, no exploration
    metrics, curves = evaluate_agent(agent, contracts, pcfg, dcfg, spy)   # test contracts 26-32'''
    env_line = " · ".join(f"{k} {v}" for k, v in env.items() if k in ("OS", "Python", "torch", "numpy", "pandas"))
    rep.section("2. 재현 과정: 저장된 가중치 → 추론 → 학습 당시 결과와 대조", (
        f"<p>학습은 하지 않습니다. 이 PC({esc(env_line)})에서 저장된 가중치를 CPU로 불러와 테스트 계약 26–32를 "
        f"다시 추론하고, 학습 직후 저장해 둔 결과와 비교했습니다 (허용 오차 {TOL:g}).</p>"
        + (f'<p class="big">{badge(n_ok == len(vt), f"재현 일치 {n_ok}/{len(vt)}", f"일치 {n_ok}/{len(vt)}")}</p>' if len(vt) else "")
        + code_block(src, "핵심 코드 (요약)")
        + df_html(pd.DataFrame(wrows).set_index("run"), {"size (KB)": "{:,.0f}", "inference (s)": "{:.1f}"})
        + (df_html(vt, {"max |Δ metric|": "{:.1e}", "same action": PCT}) if len(vt) else "")
        + (f"<ul class='note'>{''.join(f'<li>{esc(x)}</li>' for x in notes)}</ul>" if notes else "")
        + "<details><summary>행동 선택 코드 보기 (agent.py)</summary>"
        + code_block(inspect.getsource(MultiAgentDQN.q_values) + "\n" + inspect.getsource(MultiAgentDQN.select_action))
        + "</details>"))
    return results, bench, bcurves, t5, algo_names, (n_ok, len(vt))


# ----------------------------------------------------------------------------- 3. results
def results_section(rep, results, bcurves, bench, t5, algo_names):
    first = {a: next(n for n, v in results.items() if v[0] == a) for a in algo_names}
    names_all = algo_names + list(bench)
    cnames = list(bench["B&H"].index)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k in names_all:
        src = results[first[k]][3] if k in first else bcurves[k]
        cum = np.exp(np.cumsum(np.concatenate([src[c]["log_r"] for c in cnames])))
        peak = np.maximum.accumulate(cum)
        ax1.plot(cum - 1, label=f"{k} ({first[k]})" if k in first else k, color=COLORS[k], lw=1.8 if k in first else 1.0)
        ax2.plot(-(peak - cum) / peak, color=COLORS[k], lw=1.0)
    for ax in (ax1, ax2):
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.axhline(0, color="k", lw=0.5)
    ax1.set_ylabel("cumulative return")
    ax2.set_ylabel("drawdown")
    ax2.set_xlabel("30-min steps (test contracts 26-32 placed serially)")
    ax1.legend(ncol=3, fontsize=8)
    ax1.set_title("Test period: cumulative return and drawdown")
    avg = t5.loc["Average"].unstack().reindex(index=names_all, columns=METRICS)
    best = avg["AS"].idxmax()
    nseed = ", ".join(f"{a} {sum(v[0] == a for v in results.values())}개" for a in algo_names)
    rep.section("3. 결과: Table 5 (테스트 7개 계약 평균)", (
        f"<p>AR 연율 수익 · MDD 최대낙폭 · AS 연율 Sortino. DQN/DDQN은 시드 평균({nseed}), 벤치마크는 같은 "
        f"시뮬레이터·같은 비용으로 다시 계산했습니다. 약 2개월 계약 수익을 연율화하므로 AR은 크게 부풀려질 수 있습니다.</p>"
        + df_html(avg, {"AR": SPCT, "MDD": PCT, "AS": "{:+.2f}"})
        + callout(f"Sortino 기준 1위는 <b>{best}</b>. "
                  + " / ".join(f"{a}: AR {avg.loc[a, 'AR']:+.0%}, MDD {avg.loc[a, 'MDD']:.0%}" for a in algo_names)
                  + f" / B&amp;H: AR {avg.loc['B&H', 'AR']:+.0%}")
        + fig_html(fig, "cumulative")
        + "<details><summary>계약별 전체 표 펼치기</summary>"
        + df_html(t5, {"AR": SPCT, "MDD": PCT, "AS": "{:+.2f}"}) + "</details>"))


# ----------------------------------------------------------------------------- 4. trading behaviour
def behaviour_section(rep, results, contracts, algo_names, pcfg, bars_per_day):
    test = contracts[N_TRAIN:]
    cnames = [c["name"] for c in test]
    rows, react = [], []
    for n, (algo, seed, res, curves) in results.items():
        acts = np.concatenate([curves[c]["actions"] for c in cnames])
        pos_all, ret_all, prev_all, act_all = [], [], [], []
        hold_runs = []
        for c in test:
            pos = np.asarray(curves[c["name"]]["position"], float)
            r = step_returns(c, len(pos), pcfg.SW)
            pos, r = pos[:len(r)], r[:len(pos)]
            prev = np.r_[np.nan, r[:-1]]                         # return of the bar just before the decision
            act = np.asarray(curves[c["name"]]["actions"], float)[:len(pos)]
            pos_all.append(pos); ret_all.append(r); prev_all.append(prev); act_all.append(act)
            hold_runs += run_lengths(np.sign(pos))
        pos, r, prev, act = map(np.concatenate, (pos_all, ret_all, prev_all, act_all))
        on = (pos != 0) & (r != 0)
        hit = float((np.sign(pos[on]) == np.sign(r[on])).mean()) if on.any() else np.nan
        rows.append({"run": n, "hold (action 0)": (acts == 0).mean(), "trades / day": (acts != 0).mean() * bars_per_day,
                     "long time": (pos > 0).mean(), "flat time": (pos == 0).mean(), "short time": (pos < 0).mean(),
                     "mean |position|": np.abs(pos).mean(),
                     "avg holding (h)": np.mean(hold_runs) / 2 if hold_runs else np.nan,
                     "hit rate": hit})
        ok = ~np.isnan(prev)
        up, dn = ok & (prev > 0), ok & (prev < 0)
        cr = float(np.corrcoef(act[ok], prev[ok])[0, 1]) if act[ok].std() > 0 else np.nan
        react.append({"run": n, "mean action after UP bar": act[up].mean(), "after DOWN bar": act[dn].mean(),
                      "corr(action, previous return)": cr, "significance band (95%)": 1.96 / np.sqrt(ok.sum())})
    bt = pd.DataFrame(rows).set_index("run")
    rt = pd.DataFrame(react).set_index("run")

    # action distribution vs paper
    dist = {}
    for a in algo_names:
        acts = np.concatenate([c["actions"] for v in results.values() if v[0] == a for c in v[3].values()])
        cnt = pd.Series(acts).value_counts().reindex(ACTIONS, fill_value=0)
        dist[a] = cnt / cnt.sum() * 100
    dist = pd.DataFrame(dist)
    fig, ax = plt.subplots(figsize=(10, 3.0))
    w = 0.8 / max(1, len(algo_names))
    for i, a in enumerate(algo_names):
        ax.bar(np.arange(len(ACTIONS)) + (i - (len(algo_names) - 1) / 2) * w, dist[a], w, color=COLORS[a], label=a)
    ax.set_xticks(range(len(ACTIONS)))
    ax.set_xticklabels([f"{x:+.2f}" for x in ACTIONS])
    ax.set_yscale("log")
    ax.set_ylabel("share of steps (%, log)")
    ax.set_xlabel("action = change of position")
    ax.legend(fontsize=8)
    ax.set_title("Action distribution on test contracts (all seeds)")
    fig_dist = fig_html(fig, "actions")
    hold_tbl = pd.DataFrame({"reproduction hold %": [dist.loc[0.0, a] for a in algo_names],
                             "paper hold % (Table 7)": [PAPER_HOLD.get(a, np.nan) for a in algo_names]}, index=algo_names)

    # per-contract long / flat / short of each algo's first run
    first = {a: next(n for n, v in results.items() if v[0] == a) for a in algo_names}
    fig, axes = plt.subplots(1, len(algo_names), figsize=(10, 2.8), sharey=True, squeeze=False)
    for ax, a in zip(axes[0], algo_names):
        L, F, S = [], [], []
        for c in cnames:
            p = np.asarray(results[first[a]][3][c]["position"])
            L.append((p > 0).mean()); F.append((p == 0).mean()); S.append((p < 0).mean())
        x = np.arange(len(cnames))
        ax.bar(x, L, color="#3b6fd6", label="long")
        ax.bar(x, F, bottom=L, color="#dddddd", label="flat")
        ax.bar(x, S, bottom=np.add(L, F), color="#d63b3b", label="short")
        ax.set_xticks(x)
        ax.set_xticklabels([c.split()[-1] for c in cnames])
        ax.set_title(f"{a} ({first[a]}): time share by contract", fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig_share = fig_html(fig, "share")

    # positions across the whole test period
    price = np.concatenate([c["prices"][pcfg.SW - 1:-1] for c in test])
    fig, axes = plt.subplots(len(algo_names) + 1, 1, figsize=(10, 1.9 * (len(algo_names) + 1)), sharex=True)
    axes[0].plot(price, color="k", lw=0.8)
    axes[0].set_ylabel("price")
    axes[0].set_title("Test period: price and position chosen by each agent (contracts 26-32 placed serially)")
    edges = np.cumsum([len(c["prices"]) - pcfg.SW for c in test])[:-1]
    for ax, a in zip(axes[1:], algo_names):
        p = np.concatenate([results[first[a]][3][c]["position"] for c in cnames])
        x = np.arange(len(p))
        ax.fill_between(x, 0, p, where=p > 0, color="#3b6fd6", alpha=0.6, step="post")
        ax.fill_between(x, 0, p, where=p < 0, color="#d63b3b", alpha=0.6, step="post")
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(f"{a}\nposition")
    for ax in axes:
        for e in edges:
            ax.axvline(e, color="#bbbbbb", lw=0.5)
    axes[-1].set_xlabel("30-min steps")
    fig_pos = fig_html(fig, "positions")

    def trend_word(v, band):
        if np.isnan(v):
            return "행동 변화가 없어 판단 불가"
        if abs(v) <= band:
            return f"직전 30분 움직임과 유의한 관계 없음 (상관 {v:+.3f})"
        strength = "약한 " if abs(v) < 0.1 else ""
        return f"{strength}{'추세 추종: 오르면 사고 내리면 팖' if v > 0 else '역추세: 오르면 팔고 내리면 삼'} (상관 {v:+.3f})"
    msg_hold = " / ".join(f"{a} {hold_tbl.loc[a, 'reproduction hold %']:.1f}% (논문 {PAPER_HOLD.get(a, float('nan')):.1f}%)"
                          for a in algo_names)
    msg_hit = " / ".join(f"{n} {bt.loc[n, 'hit rate']:.1%}" for n in bt.index)
    rep.section("4. 매매 행태 분석", (
        "<h3>4-1. 행동 분포: 논문 Table 7과 비교</h3>" + fig_dist
        + "<div class='two'>" + df_html(hold_tbl, {"reproduction hold %": "{:.1f}", "paper hold % (Table 7)": "{:.1f}"})
        + callout(f"보유(행동 0) 비율: {msg_hold}. 가장 자주 고른 행동: "
                  + ", ".join(f"{a} {dist[a].idxmax():+.2f} ({dist[a].max():.1f}%)" for a in algo_names) + ".")
        + "</div><details><summary>행동별 비율 표 (%)</summary>"
        + df_html(dist.rename(index=lambda x: f"{x:+.2f}").T, default="{:.1f}") + "</details>"
        + "<h3>4-2. 실행별 매매 지표</h3>"
        + df_html(bt, {"hold (action 0)": PCT, "trades / day": "{:.1f}", "long time": PCT, "flat time": PCT,
                       "short time": PCT, "mean |position|": "{:.2f}", "avg holding (h)": "{:.1f}", "hit rate": PCT})
        + "<p class='small'>trades/day = 행동≠0 비율 × 하루 봉 수 · long/flat/short time = 해당 포지션으로 보낸 시간 비율 · "
          "avg holding = 같은 방향 포지션이 이어진 평균 시간 · hit rate = 포지션을 들고 있던 30분 중 그 방향으로 가격이 "
          "움직인 비율 (50%면 동전 던지기 수준)</p>"
        + callout(f"방향 적중률: {msg_hit} (50% = 무작위 수준). 적중률이 50%를 넘더라도 거래가 잦으면 "
                  f"거래비용 때문에 순수익은 음수가 될 수 있습니다.")
        + "<h3>4-3. 직전 30분 움직임에 대한 반응</h3>"
        + "<p>직전 30분 봉이 올랐을 때와 내렸을 때 에이전트가 고른 행동(포지션 변화량)의 평균입니다. "
          "상관이 신뢰대 안이면 직전 움직임에 반응한다고 보기 어렵습니다.</p>"
        + df_html(rt, {"mean action after UP bar": "{:+.4f}", "after DOWN bar": "{:+.4f}",
                       "corr(action, previous return)": "{:+.3f}", "significance band (95%)": "±{:.3f}"})
        + callout("<br>".join(f"{n}: {trend_word(rt.loc[n, 'corr(action, previous return)'], rt.loc[n, 'significance band (95%)'])}"
                              for n in rt.index))
        + "<h3>4-4. 계약별 포지션 구성과 시계열</h3>" + fig_share + fig_pos))
    rep.log("[4/4] behaviour: hold share " + ", ".join(f"{a} {hold_tbl.loc[a, 'reproduction hold %']:.1f}%" for a in algo_names))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Reproduce test results from saved weights (no training).")
    ap.add_argument("--tag", default="real", help="results/<tag> folder (real, real_notc, ...)")
    ap.add_argument("--runs", nargs="*", default=None, help="e.g. dqn_seed0 ddqn_seed1 (default: all *.pt)")
    ap.add_argument("--out", default=None, help="HTML path (default: results/<tag>/inference_report.html)")
    ap.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 = most reproducible)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rdir = os.path.join(HERE, "results", args.tag)
    if not os.path.isdir(rdir):
        sys.exit(f"results folder not found: {rdir}")
    out_html = args.out or os.path.join(rdir, "inference_report.html")
    rep, T0 = Report(), time.time()
    env = {"실행 시각": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "OS": f"{platform.system()} {platform.release()}", "Python": platform.python_version(),
           "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
           "scikit-learn": sklearn.__version__, "명령": "python " + " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:])}
    rep.log(f"[0/4] {env['OS']} | Python {env['Python']} | torch {env['torch']} | results/{args.tag}")

    pcfg, dcfg, bars = settings_from_tag(args.tag)
    spy = bars_per_year(bars)
    contracts = make_contracts(bars)
    scale_contract_features(contracts)

    bars_per_day = data_analysis(rep, bars, contracts, pcfg, spy)
    results, bench, bcurves, t5, algo_names, (n_ok, n_all) = reproduce(
        rep, rdir, args.runs, contracts, pcfg, dcfg, spy, env)
    results_section(rep, results, bcurves, bench, t5, algo_names)
    rep.log("[3/4] results: Table 5 written to inference_table5.csv")
    behaviour_section(rep, results, contracts, algo_names, pcfg, bars_per_day)

    secs = time.time() - T0
    rep.log(f"done in {secs:.0f}s -> {os.path.relpath(out_html, HERE)}")
    rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in env.items())
    rep.section("실행 환경 · 로그", (
        f'<table class="kv">{rows}</table><pre class="log">{esc(chr(10).join(rep.log_lines))}</pre>'
        "<p>같은 결과를 직접 얻으려면 제출 폴더에서:</p>"
        + code_block("pip install -r requirements.txt\npython inference.py")))
    write_html(out_html, rep, n_ok, n_all, secs, env, bars, contracts)
    print(f"HTML report: {out_html}")


# ----------------------------------------------------------------------------- html
CSS = """
:root{--ink:#1b2333;--muted:#5d6676;--line:#e3e6ec;--navy:#14255e;--bg:#f6f7fa;--ok:#1d7a46;--warn:#b0561a}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,"Segoe UI","Malgun Gothic","Apple SD Gothic Neo",
"Noto Sans KR",sans-serif;color:var(--ink);background:var(--bg);line-height:1.6}
header{background:var(--navy);color:#fff;padding:30px 24px}header .in,main{max-width:1040px;margin:0 auto}
header h1{margin:0 0 6px;font-size:23px}header p{margin:2px 0;opacity:.85;font-size:14px}
.summary{display:flex;gap:12px;flex-wrap:wrap;margin-top:16px}.summary div{background:rgba(255,255,255,.12);
border-radius:8px;padding:8px 14px;font-size:13px}.summary b{font-size:17px;display:block}
nav{max-width:1040px;margin:14px auto 0;padding:0 24px;font-size:14px}nav a{color:var(--navy);margin-right:14px}
main{padding:0 24px 48px}section{background:#fff;border:1px solid var(--line);border-radius:10px;
padding:20px 24px;margin:18px 0}h2{margin:0 0 10px;font-size:19px;color:var(--navy)}h3{font-size:15.5px;margin:22px 0 6px}
pre.code{background:#0f172a;color:#e2e8f0;padding:12px 14px;border-radius:8px;overflow-x:auto;font-size:12.5px;
line-height:1.45}pre.log{background:#f1f3f7;padding:12px;border-radius:8px;font-size:12.5px;overflow-x:auto}
.cap{font-size:12.5px;color:var(--muted);margin:12px 0 4px}code{background:#eef1f6;padding:1px 5px;border-radius:4px;
font-size:13px}table{border-collapse:collapse;font-size:13px;margin:8px 0;max-width:100%;display:block;overflow-x:auto}
.tbl th,.tbl td,.kv th,.kv td{border-bottom:1px solid var(--line);padding:5px 10px;text-align:right;white-space:nowrap}
.tbl thead th{background:#f1f3f7}.tbl tbody th{text-align:left}.kv th{text-align:left;color:var(--muted);font-weight:500}
.kv td{text-align:left}img{max-width:100%;margin-top:10px;border:1px solid var(--line);border-radius:6px}
.callout{background:#eef2fb;border-radius:8px;padding:10px 14px;margin:10px 0;font-size:14px}
.two{display:flex;gap:18px;align-items:flex-start;flex-wrap:wrap}.two .callout{flex:1;min-width:280px}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:12.5px;font-weight:600;color:#fff}
.badge.ok{background:var(--ok)}.badge.warn{background:var(--warn)}.big .badge{font-size:15px;padding:4px 14px}
details{margin:8px 0}summary{cursor:pointer;color:var(--navy)}.small{font-size:12.5px;color:var(--muted)}
.note{font-size:13px;color:var(--warn)}footer{text-align:center;color:var(--muted);font-size:12.5px;padding-bottom:32px}
"""


def write_html(path, rep, n_ok, n_all, secs, env, bars, contracts):
    status = (f"재현 일치 {n_ok}/{n_all}" if n_ok == n_all else f"일치 {n_ok}/{n_all}") if n_all else "비교 대상 없음"
    test = contracts[N_TRAIN:]
    head = f"""<header><div class="in">
<h1>멀티에이전트 GRU-DQN / DDQN 금 선물 트레이딩: 데이터 · 결과 분석과 재현</h1>
<p>Massahi &amp; Mahootchi (2024), "A deep Q-learning based algorithmic trading system for commodity futures markets",
Expert Systems With Applications 237, 121711</p>
<div class="summary"><div>데이터<b>XAU/USD 30분 봉 {len(bars):,}개</b></div>
<div>테스트 구간<b>{test[0]['start']:%Y-%m-%d} ~ {test[-1]['end']:%Y-%m-%d}</b></div>
<div>재현 검증<b>{esc(status)}</b></div><div>실행<b>{secs:.0f}초 · {esc(env['OS'].split(' ')[0])} · torch {esc(env['torch'])}</b></div></div>
</div></header>"""
    nav = "<nav>" + "".join(f'<a href="#s{i}">{esc(t.split(":")[0])}</a>' for i, (t, _) in enumerate(rep.sections)) + "</nav>"
    body = "".join(f'<section id="s{i}"><h2>{esc(t)}</h2>{b}</section>' for i, (t, b) in enumerate(rep.sections))
    doc = (f'<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f"<title>GRU-DQN/DDQN 금 선물: 데이터·결과 분석과 재현</title><style>{CSS}</style></head><body>{head}{nav}"
           f"<main>{body}</main><footer>generated by inference.py · {esc(env['실행 시각'])}</footer></body></html>")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


if __name__ == "__main__":
    main()
