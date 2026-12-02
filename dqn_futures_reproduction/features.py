"""
Market representative features, as listed in Table 2 of the paper:

    LR   - Logarithmic return of the previous period
    MA   - Moving average
    RSI  - Relative strength index
    SAR  - Parabolic stop-and-reverse
    CCI  - Commodity channel index
    ATR  - Average true range
    BAP  - Best ask price
    BBP  - Best bid price
    OBI  - Order book imbalance

Input: a per-contract OHLCV(+LOB) DataFrame with columns
    ['open','high','low','close','volume','best_ask','best_bid',
     'bid_depth_vol','ask_depth_vol']
sampled at fixed (e.g. 30-minute) snapshots, as described in section 3.1.

Output: a DataFrame with the 9 market-representative feature columns
(N_F = 9 in Table 4), robust-scaled per Section 3.1 ("Robust Scalar ...
10th and 90th quantiles").
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

FEATURE_COLUMNS = ["LR", "MA", "RSI", "SAR", "CCI", "ATR", "BAP", "BBP", "OBI"]


def _log_return(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def _moving_average(close: pd.Series, window: int = 10) -> pd.Series:
    return close.rolling(window, min_periods=1).mean()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window, min_periods=1).mean()
    avg_loss = loss.rolling(window, min_periods=1).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _parabolic_sar(high: pd.Series, low: pd.Series, af_step: float = 0.02,
                    af_max: float = 0.2) -> pd.Series:
    """Simplified Wilder Parabolic SAR."""
    n = len(high)
    sar = np.zeros(n)
    if n == 0:
        return pd.Series(sar, index=high.index)
    uptrend = True
    ep = high.iloc[0]
    af = af_step
    sar[0] = low.iloc[0]
    for i in range(1, n):
        prev_sar = sar[i - 1]
        if uptrend:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = min(sar[i], low.iloc[i - 1])
            if high.iloc[i] > ep:
                ep = high.iloc[i]
                af = min(af + af_step, af_max)
            if low.iloc[i] < sar[i]:
                uptrend = False
                sar[i] = ep
                ep = low.iloc[i]
                af = af_step
        else:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = max(sar[i], high.iloc[i - 1])
            if low.iloc[i] < ep:
                ep = low.iloc[i]
                af = min(af + af_step, af_max)
            if high.iloc[i] > sar[i]:
                uptrend = True
                sar[i] = ep
                ep = high.iloc[i]
                af = af_step
    return pd.Series(sar, index=high.index)


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20) -> pd.Series:
    tp = (high + low + close) / 3
    ma = tp.rolling(window, min_periods=1).mean()
    md = tp.rolling(window, min_periods=1).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    md = md.replace(0, np.nan)
    cci = (tp - ma) / (0.015 * md)
    return cci.fillna(0.0)


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=1).mean()


def _order_book_imbalance(bid_depth_vol: pd.Series, ask_depth_vol: pd.Series) -> pd.Series:
    """OBI = cumulative bid volume / cumulative ask volume at available depth (Section 3.1).
    (+1 smoothing avoids division by zero in quiet bars.)"""
    return (bid_depth_vol + 1.0) / (ask_depth_vol + 1.0)


def compute_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all 9 market representative features (Table 2) from raw OHLCV+LOB data."""
    out = pd.DataFrame(index=df.index)
    out["LR"] = _log_return(df["close"]).fillna(0.0)
    out["MA"] = _moving_average(df["close"])
    out["RSI"] = _rsi(df["close"])
    out["SAR"] = _parabolic_sar(df["high"], df["low"])
    out["CCI"] = _cci(df["high"], df["low"], df["close"])
    out["ATR"] = _atr(df["high"], df["low"], df["close"])
    out["BAP"] = df["best_ask"]
    out["BBP"] = df["best_bid"]
    out["OBI"] = _order_book_imbalance(df["bid_depth_vol"], df["ask_depth_vol"])
    out = out.bfill().ffill().fillna(0.0)
    return out[FEATURE_COLUMNS]


def robust_scale_features(train_features: pd.DataFrame, *other_features: pd.DataFrame):
    """
    Fit a RobustScaler (10th-90th quantile range, as in Section 3.1) on the
    training features and apply it to the training set plus any number of
    additional (e.g. validation / test) feature sets.
    """
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    scaled_train = pd.DataFrame(
        scaler.fit_transform(train_features), index=train_features.index,
        columns=train_features.columns,
    )
    scaled_others = [
        pd.DataFrame(scaler.transform(f), index=f.index, columns=f.columns)
        for f in other_features
    ]
    return (scaled_train, *scaled_others, scaler) if scaled_others else (scaled_train, scaler)
