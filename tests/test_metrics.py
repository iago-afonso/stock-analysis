"""Tests for the portfolio risk metrics module."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.metrics import (
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    cvar,
    summary,
)


@pytest.fixture
def daily_returns():
    """Return a realistic daily returns series."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0.0004, 0.015, size=252))


@pytest.fixture
def positive_returns():
    """Return a series with only positive returns."""
    return pd.Series([0.01, 0.005, 0.02, 0.003, 0.015] * 50)


@pytest.fixture
def negative_returns():
    """Return a series with only negative returns."""
    return pd.Series([-0.01, -0.005, -0.02, -0.003, -0.015] * 50)


@pytest.fixture
def zero_returns():
    """Return a flat returns series."""
    return pd.Series([0.0] * 252)


# ---------- Sharpe Ratio ----------

class TestSharpeRatio:
    def test_positive_for_positive_mean(self, daily_returns):
        result = sharpe_ratio(daily_returns)
        assert result > 0

    def test_zero_for_zero_returns(self, zero_returns):
        result = sharpe_ratio(zero_returns)
        assert result == 0.0

    def test_higher_with_lower_risk_free(self, daily_returns):
        high_rf = sharpe_ratio(daily_returns, risk_free_rate=0.05)
        low_rf = sharpe_ratio(daily_returns, risk_free_rate=0.0)
        assert low_rf > high_rf

    def test_scales_with_sqrt_periods(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, size=252))
        daily = sharpe_ratio(returns, periods_per_year=1)
        annual = sharpe_ratio(returns, periods_per_year=252)
        assert annual == pytest.approx(daily * np.sqrt(252), rel=1e-10)


# ---------- Sortino Ratio ----------

class TestSortinoRatio:
    def test_higher_than_sharpe(self, daily_returns):
        # Sortino should be >= Sharpe when there are positive returns
        s = sharpe_ratio(daily_returns)
        so = sortino_ratio(daily_returns)
        assert so >= s

    def test_inf_for_all_positive(self, positive_returns):
        result = sortino_ratio(positive_returns)
        assert result == np.inf

    def test_zero_for_zero_returns(self, zero_returns):
        result = sortino_ratio(zero_returns)
        assert result == 0.0

    def test_finite_for_negative_returns(self, negative_returns):
        result = sortino_ratio(negative_returns)
        assert np.isfinite(result)
        assert result < 0


# ---------- Max Drawdown ----------

class TestMaxDrawdown:
    def test_negative_value(self, daily_returns):
        result = max_drawdown(daily_returns)
        assert result <= 0

    def test_zero_for_always_positive(self, positive_returns):
        result = max_drawdown(positive_returns)
        assert result == 0.0

    def test_known_drawdown(self):
        # Price goes 1 -> 1.1 -> 0.88 -> 0.968 (20% drawdown from 1.1 peak)
        returns = pd.Series([0.10, -0.20, 0.10])
        result = max_drawdown(returns)
        assert result == pytest.approx(-0.20, rel=1e-10)

    def test_bounded_by_minus_one(self, negative_returns):
        result = max_drawdown(negative_returns)
        assert result >= -1.0


# ---------- CVaR ----------

class TestCVaR:
    def test_negative_value(self, daily_returns):
        result = cvar(daily_returns)
        assert result < 0

    def test_worse_than_var(self, daily_returns):
        var_95 = daily_returns.quantile(0.05)
        cvar_95 = cvar(daily_returns, confidence=0.95)
        assert cvar_95 <= var_95

    def test_higher_confidence_gives_worse_cvar(self, daily_returns):
        cvar_90 = cvar(daily_returns, confidence=0.90)
        cvar_99 = cvar(daily_returns, confidence=0.99)
        assert cvar_99 <= cvar_90

    def test_known_values(self):
        # Deterministic: 5% tail of sorted values
        returns = pd.Series(np.arange(-0.10, 0.10, 0.001))
        result = cvar(returns, confidence=0.95)
        # Tail is the lowest 5% of 200 values = bottom 10 values
        expected = returns.sort_values().head(10).mean()
        assert result == pytest.approx(expected, abs=1e-6)


# ---------- Summary ----------

class TestSummary:
    def test_returns_all_keys(self, daily_returns):
        result = summary(daily_returns)
        expected_keys = {
            "sharpe", "sortino", "max_drawdown", "cvar_95",
            "annualized_return", "annualized_volatility",
        }
        assert set(result.keys()) == expected_keys

    def test_all_values_are_float(self, daily_returns):
        result = summary(daily_returns)
        for value in result.values():
            assert isinstance(value, float)

    def test_consistent_with_individual_functions(self, daily_returns):
        result = summary(daily_returns)
        assert result["sharpe"] == pytest.approx(sharpe_ratio(daily_returns))
        assert result["sortino"] == pytest.approx(sortino_ratio(daily_returns))
        assert result["max_drawdown"] == pytest.approx(max_drawdown(daily_returns))
        assert result["cvar_95"] == pytest.approx(cvar(daily_returns, 0.95))

    def test_volatility_positive(self, daily_returns):
        result = summary(daily_returns)
        assert result["annualized_volatility"] > 0

    def test_with_risk_free_rate(self, daily_returns):
        r0 = summary(daily_returns, risk_free_rate=0.0)
        r5 = summary(daily_returns, risk_free_rate=0.05)
        assert r0["sharpe"] > r5["sharpe"]
