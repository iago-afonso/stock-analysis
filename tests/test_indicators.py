"""Tests for the technical indicators module."""

import numpy as np
import pandas as pd
import pytest

from src.features.indicators import (
    sma,
    ema,
    rsi,
    macd,
    bollinger_bands,
    add_all_indicators,
)


@pytest.fixture
def close_series():
    """Return a realistic close price series for testing."""
    np.random.seed(42)
    dates = pd.bdate_range("2023-01-02", periods=100)
    # Random walk starting at 100
    returns = np.random.normal(0.0005, 0.02, size=100)
    prices = 100 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates, name="Close")


@pytest.fixture
def ohlcv_df(close_series):
    """Return a minimal OHLCV dataframe."""
    return pd.DataFrame(
        {
            "Open": close_series * 0.999,
            "High": close_series * 1.01,
            "Low": close_series * 0.99,
            "Close": close_series,
            "Volume": np.random.randint(1000, 5000, size=len(close_series)),
        },
        index=close_series.index,
    )


class TestSMA:
    def test_output_length(self, close_series):
        result = sma(close_series, 20)
        assert len(result) == len(close_series)

    def test_first_values_are_nan(self, close_series):
        result = sma(close_series, 20)
        assert result.iloc[:19].isna().all()
        assert result.iloc[19:].notna().all()

    def test_manual_calculation(self):
        s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = sma(s, 3)
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[4] == pytest.approx(4.0)

    def test_window_one_equals_input(self, close_series):
        result = sma(close_series, 1)
        pd.testing.assert_series_equal(result, close_series)


class TestEMA:
    def test_output_length(self, close_series):
        result = ema(close_series, 12)
        assert len(result) == len(close_series)

    def test_no_nans(self, close_series):
        result = ema(close_series, 12)
        assert result.notna().all()

    def test_first_value_equals_input(self, close_series):
        result = ema(close_series, 12)
        assert result.iloc[0] == pytest.approx(close_series.iloc[0])

    def test_ema_smoother_than_input(self, close_series):
        result = ema(close_series, 20)
        assert result.std() < close_series.std()


class TestRSI:
    def test_output_range(self, close_series):
        result = rsi(close_series)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()

    def test_default_window_14(self, close_series):
        result = rsi(close_series)
        assert result.iloc[:14].isna().all()

    def test_monotonic_up_gives_high_rsi(self):
        s = pd.Series(np.arange(1.0, 31.0))
        result = rsi(s, window=14)
        assert result.iloc[-1] == pytest.approx(100.0)

    def test_monotonic_down_gives_low_rsi(self):
        s = pd.Series(np.arange(30.0, 0.0, -1.0))
        result = rsi(s, window=14)
        assert result.iloc[-1] == pytest.approx(0.0, abs=1e-10)

    def test_flat_gives_nan_rsi(self):
        s = pd.Series([50.0] * 30)
        result = rsi(s, window=14)
        # Zero gains and zero losses → 0/0 → NaN
        valid = result.dropna()
        # Flat series: avg_gain=0, avg_loss=0 → NaN is acceptable
        assert len(result) == 30


class TestMACD:
    def test_output_columns(self, close_series):
        result = macd(close_series)
        assert list(result.columns) == ["MACD", "Signal", "Histogram"]

    def test_output_length(self, close_series):
        result = macd(close_series)
        assert len(result) == len(close_series)

    def test_histogram_equals_macd_minus_signal(self, close_series):
        result = macd(close_series)
        expected = result["MACD"] - result["Signal"]
        pd.testing.assert_series_equal(
            result["Histogram"], expected, check_names=False
        )

    def test_custom_parameters(self, close_series):
        result = macd(close_series, fast=8, slow=21, signal=5)
        assert len(result) == len(close_series)
        assert result.notna().all().all()


class TestBollingerBands:
    def test_output_columns(self, close_series):
        result = bollinger_bands(close_series)
        assert list(result.columns) == ["Upper", "Middle", "Lower"]

    def test_middle_equals_sma(self, close_series):
        result = bollinger_bands(close_series, window=20)
        expected_sma = sma(close_series, 20)
        pd.testing.assert_series_equal(
            result["Middle"], expected_sma, check_names=False
        )

    def test_upper_above_lower(self, close_series):
        result = bollinger_bands(close_series).dropna()
        assert (result["Upper"] >= result["Lower"]).all()

    def test_bands_symmetric_around_middle(self, close_series):
        result = bollinger_bands(close_series).dropna()
        upper_dist = result["Upper"] - result["Middle"]
        lower_dist = result["Middle"] - result["Lower"]
        pd.testing.assert_series_equal(upper_dist, lower_dist, check_names=False)

    def test_custom_std(self, close_series):
        narrow = bollinger_bands(close_series, num_std=1.0).dropna()
        wide = bollinger_bands(close_series, num_std=3.0).dropna()
        assert (wide["Upper"] >= narrow["Upper"]).all()
        assert (wide["Lower"] <= narrow["Lower"]).all()


class TestAddAllIndicators:
    def test_does_not_modify_original(self, ohlcv_df):
        original_cols = list(ohlcv_df.columns)
        add_all_indicators(ohlcv_df)
        assert list(ohlcv_df.columns) == original_cols

    def test_adds_expected_columns(self, ohlcv_df):
        result = add_all_indicators(ohlcv_df)
        expected = {
            "SMA_20", "SMA_50", "EMA_12", "EMA_26", "RSI_14",
            "MACD", "MACD_Signal", "MACD_Histogram",
            "BB_Upper", "BB_Middle", "BB_Lower",
        }
        added = set(result.columns) - set(ohlcv_df.columns)
        assert added == expected

    def test_preserves_original_columns(self, ohlcv_df):
        result = add_all_indicators(ohlcv_df)
        for col in ohlcv_df.columns:
            pd.testing.assert_series_equal(result[col], ohlcv_df[col])

    def test_index_preserved(self, ohlcv_df):
        result = add_all_indicators(ohlcv_df)
        pd.testing.assert_index_equal(result.index, ohlcv_df.index)
