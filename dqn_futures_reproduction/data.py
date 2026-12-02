"""
Data loading and contract split (Section 3.1).

Real data used here: XAU/USD (spot gold) tick-by-tick best bid/ask quotes from
Dukascopy, Jan-2013 .. Jun-2018, aggregated to 30-minute snapshots by
build_dataset.py -> data/xauusd_30min_2013_2018.csv.gz

The paper's IME gold-coin futures data is confidential, so the continuous
gold series is cut into 32 consecutive, equal-length "contracts" (episodes),
mirroring the paper's 32 semiannual contracts; contracts 1-25 are used for
training and 26-32 for the out-of-sample test (no overlapping periods,
like the right-hand panel of Fig. 2).
"""

import os

import numpy as np
import pandas as pd

from config import N_CONTRACTS, N_TRAIN
from features import compute_market_features, FEATURE_COLUMNS

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data", "xauusd_30min_2013_2018.csv.gz")


def load_bars(path: str = DEFAULT_DATA) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"], index_col="time")
    return df.sort_index()


def make_contracts(bars: pd.DataFrame, n_contracts: int = N_CONTRACTS):
    """
    Computes the 9 market features on the continuous series (so indicators
    do not restart at every cut) and splits bars + features into
    `n_contracts` consecutive blocks of equal length.
    Returns list of dicts {name, start, end, prices, features(DataFrame)}.
    """
    feats = compute_market_features(bars.reset_index(drop=True))
    feats.index = bars.index
    edges = np.linspace(0, len(bars), n_contracts + 1).astype(int)
    contracts = []
    for i in range(n_contracts):
        sl = slice(edges[i], edges[i + 1])
        contracts.append({
            "name": f"Contract {i + 1}",
            "start": bars.index[sl][0], "end": bars.index[sl][-1],
            "prices": bars["close"].values[sl],
            "features": feats.iloc[sl][FEATURE_COLUMNS],
        })
    return contracts


def scale_contract_features(contracts, n_train: int = N_TRAIN):
    """Robust scaler (median removed, 10th-90th quantile range) fitted on training contracts only."""
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    scaler.fit(pd.concat([c["features"] for c in contracts[:n_train]]))
    for c in contracts:
        c["X"] = scaler.transform(c["features"]).astype(np.float32)
    return scaler


def bars_per_year(bars: pd.DataFrame) -> float:
    years = (bars.index[-1] - bars.index[0]).total_seconds() / (365.25 * 24 * 3600)
    return len(bars) / years


def synthetic_bars(n_bars: int = 66_000, seed: int = 42) -> pd.DataFrame:
    """Driftless random walk with gold-like 30-min volatility (0.1%) - a 'nothing to learn'
    control experiment, used only for --data synthetic."""
    rng = np.random.default_rng(seed)
    close = 1250.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n_bars)))
    open_ = np.r_[close[0], close[:-1]]
    wig = np.abs(rng.normal(0, close * 0.0007))
    spread = close * 0.0002
    df = pd.DataFrame({
        "open": open_, "high": np.maximum(open_, close) + wig, "low": np.minimum(open_, close) - wig,
        "close": close, "volume": rng.poisson(300, n_bars),
        "best_ask": close + spread / 2, "best_bid": close - spread / 2,
        "bid_depth_vol": rng.poisson(100, n_bars), "ask_depth_vol": rng.poisson(100, n_bars),
    }, index=pd.date_range("2013-01-01", periods=n_bars, freq="30min", name="time"))
    return df
