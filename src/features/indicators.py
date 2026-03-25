"""Technical indicators for stock price analysis."""

import pandas as pd
import numpy as np


def sma(series: pd.Series, window: int) -> pd.Series:
    """Compute Simple Moving Average.

    Parameters
    ----------
    series : pd.Series
        Price series (typically Close).
    window : int
        Lookback window in periods.

    Returns
    -------
    pd.Series
        SMA values, with NaN for the first (window - 1) entries.
    """
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Compute Exponential Moving Average.

    Parameters
    ----------
    series : pd.Series
        Price series (typically Close).
    span : int
        Span for the EWM decay factor.

    Returns
    -------
    pd.Series
        EMA values.
    """
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Relative Strength Index.

    Use the exponential moving average method (Wilder's smoothing) for
    average gains and losses.

    Parameters
    ----------
    series : pd.Series
        Price series (typically Close).
    window : int
        Lookback window in periods (default 14).

    Returns
    -------
    pd.Series
        RSI values in [0, 100].
    """
    delta = series.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Compute Moving Average Convergence Divergence.

    Parameters
    ----------
    series : pd.Series
        Price series (typically Close).
    fast : int
        Fast EMA span (default 12).
    slow : int
        Slow EMA span (default 26).
    signal : int
        Signal line EMA span (default 9).

    Returns
    -------
    pd.DataFrame
        Columns: MACD, Signal, Histogram.
    """
    ema_fast = ema(series, span=fast)
    ema_slow = ema(series, span=slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, span=signal)
    histogram = macd_line - signal_line

    return pd.DataFrame(
        {"MACD": macd_line, "Signal": signal_line, "Histogram": histogram},
        index=series.index,
    )


def bollinger_bands(
    series: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Compute Bollinger Bands.

    Parameters
    ----------
    series : pd.Series
        Price series (typically Close).
    window : int
        SMA lookback window (default 20).
    num_std : float
        Number of standard deviations for the bands (default 2.0).

    Returns
    -------
    pd.DataFrame
        Columns: Upper, Middle, Lower.
    """
    middle = sma(series, window)
    rolling_std = series.rolling(window=window).std()
    upper = middle + num_std * rolling_std
    lower = middle - num_std * rolling_std

    return pd.DataFrame(
        {"Upper": upper, "Middle": middle, "Lower": lower},
        index=series.index,
    )


def add_all_indicators(
    df: pd.DataFrame,
    close_col: str = "Close",
) -> pd.DataFrame:
    """Append all technical indicators to an OHLCV dataframe.

    Add SMA(20), SMA(50), EMA(12), EMA(26), RSI(14), MACD(12,26,9),
    and Bollinger Bands(20,2) as new columns. The original dataframe is
    not modified.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV dataframe with at least a column named `close_col`.
    close_col : str
        Name of the close price column (default "Close").

    Returns
    -------
    pd.DataFrame
        Copy of `df` with indicator columns appended.
    """
    result = df.copy()
    close = result[close_col]

    result["SMA_20"] = sma(close, 20)
    result["SMA_50"] = sma(close, 50)
    result["EMA_12"] = ema(close, 12)
    result["EMA_26"] = ema(close, 26)
    result["RSI_14"] = rsi(close, 14)

    macd_df = macd(close)
    result["MACD"] = macd_df["MACD"]
    result["MACD_Signal"] = macd_df["Signal"]
    result["MACD_Histogram"] = macd_df["Histogram"]

    bb = bollinger_bands(close)
    result["BB_Upper"] = bb["Upper"]
    result["BB_Middle"] = bb["Middle"]
    result["BB_Lower"] = bb["Lower"]

    # Volume change ratio — safe against division by zero
    if "Volume" in result.columns:
        result["Volume_Change"] = result["Volume"].pct_change()
        result["Volume_Change"] = result["Volume_Change"].replace(
            [np.inf, -np.inf], 0.0
        )

    return result
