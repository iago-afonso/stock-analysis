"""Download and cache stock data from Yahoo Finance."""

from pathlib import Path
from datetime import datetime

import pandas as pd
import yfinance as yf

DATA_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _cache_path(ticker: str) -> Path:
    """Return the local cache file path for a ticker."""
    return DATA_RAW_DIR / f"{ticker.upper().replace('^', '_')}.csv"


def _load_cache(ticker: str) -> pd.DataFrame | None:
    """Load cached data for a ticker if available."""
    path = _cache_path(ticker)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df


def _save_cache(ticker: str, df: pd.DataFrame) -> None:
    """Persist ticker data to the local cache."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(ticker)
    df.to_csv(path)


def fetch_ticker(
    ticker: str,
    start: str | datetime,
    end: str | datetime,
    force_download: bool = False,
) -> pd.DataFrame:
    """Fetch OHLCV data for a single ticker with local caching.

    Check the local cache in data/raw/ first. If cached data fully covers
    the requested date range, return it directly. Otherwise download from
    Yahoo Finance, merge with any existing cache, and persist the result.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. "PETR4.SA", "^BVSP").
    start : str or datetime
        Start date (inclusive), e.g. "2018-01-01".
    end : str or datetime
        End date (inclusive), e.g. "2024-12-31".
    force_download : bool
        Skip cache and always download fresh data.

    Returns
    -------
    pd.DataFrame
        OHLCV dataframe indexed by Date, filtered to [start, end].
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    if not force_download:
        cached = _load_cache(ticker)
        if cached is not None and len(cached) > 0:
            cache_start = cached.index.min()
            cache_end = cached.index.max()
            if cache_start <= start and cache_end >= end:
                return cached.loc[start:end].copy()

    downloaded = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )

    if downloaded.empty:
        raise ValueError(f"No data returned by yfinance for '{ticker}' "
                         f"between {start.date()} and {end.date()}")

    # Flatten MultiIndex columns that yfinance sometimes returns
    if isinstance(downloaded.columns, pd.MultiIndex):
        downloaded.columns = downloaded.columns.get_level_values(0)

    downloaded.index.name = "Date"

    # Merge with existing cache to keep the widest date range available
    cached = _load_cache(ticker)
    if cached is not None and len(cached) > 0:
        merged = pd.concat([cached, downloaded])
        merged = merged[~merged.index.duplicated(keep="last")]
        merged.sort_index(inplace=True)
    else:
        merged = downloaded

    _save_cache(ticker, merged)

    return merged.loc[start:end].copy()


def fetch_tickers(
    tickers: list[str],
    start: str | datetime,
    end: str | datetime,
    force_download: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV data for multiple tickers.

    Parameters
    ----------
    tickers : list[str]
        List of Yahoo Finance ticker symbols.
    start : str or datetime
        Start date (inclusive).
    end : str or datetime
        End date (inclusive).
    force_download : bool
        Skip cache and always download fresh data.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of ticker -> OHLCV dataframe.
    """
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_ticker(ticker, start, end, force_download)
    return results
