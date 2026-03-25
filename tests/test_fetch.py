"""Tests for the data ingestion module."""

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.ingestion.fetch import fetch_ticker, _cache_path, _load_cache, _save_cache


@pytest.fixture
def sample_ohlcv():
    """Return a small OHLCV dataframe for testing."""
    dates = pd.date_range("2023-01-02", periods=5, freq="B")
    return pd.DataFrame(
        {
            "Open": [10.0, 10.5, 11.0, 10.8, 11.2],
            "High": [10.5, 11.0, 11.5, 11.0, 11.5],
            "Low": [9.8, 10.2, 10.8, 10.5, 11.0],
            "Close": [10.2, 10.8, 11.2, 10.9, 11.4],
            "Volume": [1000, 1100, 1200, 900, 1300],
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    """Redirect DATA_RAW_DIR to a temp directory."""
    import src.ingestion.fetch as mod
    monkeypatch.setattr(mod, "DATA_RAW_DIR", tmp_path)
    return tmp_path


class TestCacheFunctions:
    def test_cache_path_normalizes_ticker(self):
        path = _cache_path("^BVSP")
        assert path.name == "_BVSP.csv"

    def test_cache_path_uppercases_ticker(self):
        path = _cache_path("petr4.sa")
        assert path.name == "PETR4.SA.csv"

    def test_save_and_load_roundtrip(self, tmp_cache, sample_ohlcv):
        _save_cache("TEST", sample_ohlcv)
        loaded = _load_cache("TEST")
        assert loaded is not None
        assert len(loaded) == len(sample_ohlcv)
        pd.testing.assert_index_equal(loaded.index, sample_ohlcv.index)

    def test_load_cache_returns_none_when_missing(self, tmp_cache):
        assert _load_cache("NONEXISTENT") is None


class TestFetchTicker:
    def test_returns_cached_data_when_range_covered(self, tmp_cache, sample_ohlcv):
        _save_cache("TEST", sample_ohlcv)
        result = fetch_ticker("TEST", "2023-01-03", "2023-01-05")
        assert len(result) == 3
        assert result.index.min() == pd.Timestamp("2023-01-03")
        assert result.index.max() == pd.Timestamp("2023-01-05")

    @patch("src.ingestion.fetch.yf.download")
    def test_downloads_when_no_cache(self, mock_download, tmp_cache, sample_ohlcv):
        mock_download.return_value = sample_ohlcv
        result = fetch_ticker("TEST", "2023-01-02", "2023-01-06")
        mock_download.assert_called_once()
        assert len(result) == 5

    @patch("src.ingestion.fetch.yf.download")
    def test_downloads_when_cache_insufficient(self, mock_download, tmp_cache, sample_ohlcv):
        # Cache only has 3 days
        partial = sample_ohlcv.iloc[:3]
        _save_cache("TEST", partial)

        mock_download.return_value = sample_ohlcv
        result = fetch_ticker("TEST", "2023-01-02", "2023-01-06")
        mock_download.assert_called_once()
        assert len(result) == 5

    @patch("src.ingestion.fetch.yf.download")
    def test_force_download_bypasses_cache(self, mock_download, tmp_cache, sample_ohlcv):
        _save_cache("TEST", sample_ohlcv)
        mock_download.return_value = sample_ohlcv
        fetch_ticker("TEST", "2023-01-02", "2023-01-06", force_download=True)
        mock_download.assert_called_once()

    @patch("src.ingestion.fetch.yf.download")
    def test_raises_on_empty_download(self, mock_download, tmp_cache):
        mock_download.return_value = pd.DataFrame()
        with pytest.raises(ValueError, match="No data returned"):
            fetch_ticker("TEST", "2023-01-02", "2023-01-06")

    @patch("src.ingestion.fetch.yf.download")
    def test_handles_multiindex_columns(self, mock_download, tmp_cache, sample_ohlcv):
        # Simulate yfinance MultiIndex columns
        multi_cols = pd.MultiIndex.from_tuples(
            [(col, "TEST") for col in sample_ohlcv.columns]
        )
        multi_df = sample_ohlcv.copy()
        multi_df.columns = multi_cols
        mock_download.return_value = multi_df

        result = fetch_ticker("TEST", "2023-01-02", "2023-01-06")
        assert not isinstance(result.columns, pd.MultiIndex)
        assert "Close" in result.columns
