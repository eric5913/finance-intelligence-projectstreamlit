"""
(One-off preprocessing - the resulting CSV is shipped in data/, so you do NOT
need to run this to reproduce the results.)

Builds 30-minute bars (same snapshot frequency as the paper, Section 3.1) from
Dukascopy XAU/USD tick-by-tick top-of-book quotes, 2013-2018 (same period as
the paper's IME gold-coin futures data).

Raw source: https://github.com/FX-Data/FX-Data-XAUUSD-DS  (branches XAUUSD-2013 .. XAUUSD-2018)
    git clone --depth 1 -b XAUUSD-2015 https://github.com/FX-Data/FX-Data-XAUUSD-DS y2015
Each hourly file: time, bid, ask, ask_vol, bid_vol (prices stored /100;
volumes are all 0 in this feed).

Output columns (schema expected by features.py):
    open, high, low, close   : OHLC of the mid quote inside the bar
    volume                   : number of quote updates (tick count)
    best_ask, best_bid       : last best ask / best bid of the bar  (real LOB top-of-book)
    bid_depth_vol            : # quote updates where the mid moved UP   (buy-pressure proxy)
    ask_depth_vol            : # quote updates where the mid moved DOWN (sell-pressure proxy)
The feed has no depth volumes, so OBI = bid_depth_vol / ask_depth_vol is a
quote-imbalance proxy for the paper's "cumulative bid volume / ask volume".

Usage: python build_dataset.py <raw_root_with_y2013..y2018> data/xauusd_30min_2013_2018.csv.gz
"""

import glob
import os
import sys

import numpy as np
import pandas as pd


def bars_from_hour_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["time", "bid", "ask", "av", "bv"])
    if df.empty:
        return None
    df["time"] = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M:%S.%f")
    df["bid"] *= 100.0
    df["ask"] *= 100.0
    df = df[(df["ask"] >= df["bid"]) & (df["bid"] > 0)]
    df["mid"] = (df["bid"] + df["ask"]) / 2
    dmid = df["mid"].diff()
    df["up"] = (dmid > 0).astype(int)
    df["down"] = (dmid < 0).astype(int)
    g = df.set_index("time").resample("30min")
    out = pd.DataFrame({
        "open": g["mid"].first(), "high": g["mid"].max(), "low": g["mid"].min(),
        "close": g["mid"].last(), "volume": g["mid"].count(),
        "best_ask": g["ask"].last(), "best_bid": g["bid"].last(),
        "bid_depth_vol": g["up"].sum(), "ask_depth_vol": g["down"].sum(),
    })
    return out[out["volume"] > 0]


def main(raw_root: str, out_path: str):
    files = sorted(glob.glob(os.path.join(raw_root, "y20*", "XAUUSD", "*", "*", "*_ticks.csv")))
    print(f"{len(files)} hourly tick files")
    parts = []
    for i, f in enumerate(files):
        b = bars_from_hour_file(f)
        if b is not None:
            parts.append(b)
        if i % 5000 == 0:
            print(i, f)
    bars = pd.concat(parts).sort_index()
    bars = bars[~bars.index.duplicated(keep="first")]
    bars.index.name = "time"
    bars = bars.round({"open": 3, "high": 3, "low": 3, "close": 3, "best_ask": 3, "best_bid": 3})
    bars.to_csv(out_path)
    print(bars.shape, bars.index.min(), bars.index.max())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
