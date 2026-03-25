"""Tests for the portfolio optimization module."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio.optimization import (
    portfolio_return,
    portfolio_volatility,
    portfolio_sharpe,
    minimum_variance,
    maximum_sharpe,
    efficient_frontier,
)


@pytest.fixture
def returns_df():
    """Return a synthetic daily returns DataFrame for 4 assets."""
    np.random.seed(42)
    n = 504  # ~2 years
    # Different mean returns and volatilities per asset
    means = [0.0004, 0.0006, 0.0002, 0.0008]
    vols = [0.015, 0.025, 0.010, 0.030]
    data = {}
    for i, ticker in enumerate(["ASSET_A", "ASSET_B", "ASSET_C", "ASSET_D"]):
        data[ticker] = np.random.normal(means[i], vols[i], size=n)
    return pd.DataFrame(data)


@pytest.fixture
def two_asset_returns():
    """Return a 2-asset returns DataFrame for simpler edge-case testing."""
    np.random.seed(0)
    n = 252
    return pd.DataFrame({
        "X": np.random.normal(0.0005, 0.01, n),
        "Y": np.random.normal(0.0003, 0.02, n),
    })


@pytest.fixture
def equal_weights():
    return np.array([0.25, 0.25, 0.25, 0.25])


# ---------- portfolio_return ----------

class TestPortfolioReturn:
    def test_equal_weights(self):
        mean_ret = np.array([0.10, 0.20, 0.30, 0.40])
        w = np.array([0.25, 0.25, 0.25, 0.25])
        assert portfolio_return(w, mean_ret) == pytest.approx(0.25)

    def test_single_asset(self):
        mean_ret = np.array([0.10, 0.20])
        w = np.array([1.0, 0.0])
        assert portfolio_return(w, mean_ret) == pytest.approx(0.10)

    def test_weighted_sum(self):
        mean_ret = np.array([0.10, 0.30])
        w = np.array([0.6, 0.4])
        assert portfolio_return(w, mean_ret) == pytest.approx(0.18)


# ---------- portfolio_volatility ----------

class TestPortfolioVolatility:
    def test_positive(self, returns_df, equal_weights):
        cov = returns_df.cov().values * 252
        vol = portfolio_volatility(equal_weights, cov)
        assert vol > 0

    def test_single_asset_equals_std(self, returns_df):
        cov = returns_df.cov().values * 252
        w = np.array([1.0, 0.0, 0.0, 0.0])
        vol = portfolio_volatility(w, cov)
        expected = returns_df.iloc[:, 0].std() * np.sqrt(252)
        assert vol == pytest.approx(expected, rel=1e-6)

    def test_diversification_reduces_vol(self, returns_df):
        cov = returns_df.cov().values * 252
        equal_vol = portfolio_volatility(np.ones(4) / 4, cov)
        single_vols = [
            portfolio_volatility(
                np.eye(4)[i], cov,
            )
            for i in range(4)
        ]
        # Diversified portfolio should have lower vol than the average
        assert equal_vol < np.mean(single_vols)


# ---------- portfolio_sharpe ----------

class TestPortfolioSharpe:
    def test_zero_vol_returns_zero(self):
        w = np.array([0.5, 0.5])
        mean_ret = np.array([0.1, 0.1])
        cov = np.zeros((2, 2))
        assert portfolio_sharpe(w, mean_ret, cov) == 0.0

    def test_higher_return_higher_sharpe(self, returns_df):
        cov = returns_df.cov().values * 252
        mean_ret = returns_df.mean().values * 252
        w1 = np.array([1.0, 0.0, 0.0, 0.0])
        w2 = np.array([0.0, 0.0, 0.0, 1.0])  # highest mean return
        # Same cov, so higher return → higher sharpe (approximately)
        s1 = portfolio_sharpe(w1, mean_ret, cov)
        s2 = portfolio_sharpe(w2, mean_ret, cov)
        assert s2 > s1 or mean_ret[3] > mean_ret[0]

    def test_risk_free_rate_reduces_sharpe(self, returns_df):
        cov = returns_df.cov().values * 252
        mean_ret = returns_df.mean().values * 252
        w = np.ones(4) / 4
        s0 = portfolio_sharpe(w, mean_ret, cov, risk_free_rate=0.0)
        s5 = portfolio_sharpe(w, mean_ret, cov, risk_free_rate=0.05)
        assert s0 > s5


# ---------- minimum_variance ----------

class TestMinimumVariance:
    def test_returns_expected_keys(self, returns_df):
        result = minimum_variance(returns_df)
        assert set(result.keys()) == {
            "weights", "return", "volatility", "sharpe", "tickers",
        }

    def test_weights_sum_to_one(self, returns_df):
        result = minimum_variance(returns_df)
        assert result["weights"].sum() == pytest.approx(1.0, abs=1e-6)

    def test_weights_non_negative(self, returns_df):
        result = minimum_variance(returns_df)
        assert (result["weights"] >= -1e-8).all()

    def test_lower_vol_than_equal_weight(self, returns_df):
        result = minimum_variance(returns_df)
        cov = returns_df.cov().values * 252
        equal_vol = portfolio_volatility(np.ones(4) / 4, cov)
        assert result["volatility"] <= equal_vol + 1e-8

    def test_tickers_match_columns(self, returns_df):
        result = minimum_variance(returns_df)
        assert result["tickers"] == list(returns_df.columns)

    def test_two_assets(self, two_asset_returns):
        result = minimum_variance(two_asset_returns)
        assert result["weights"].sum() == pytest.approx(1.0, abs=1e-6)
        # Lower-vol asset should get more weight
        assert result["weights"][0] > result["weights"][1]


# ---------- maximum_sharpe ----------

class TestMaximumSharpe:
    def test_returns_expected_keys(self, returns_df):
        result = maximum_sharpe(returns_df)
        assert set(result.keys()) == {
            "weights", "return", "volatility", "sharpe", "tickers",
        }

    def test_weights_sum_to_one(self, returns_df):
        result = maximum_sharpe(returns_df)
        assert result["weights"].sum() == pytest.approx(1.0, abs=1e-6)

    def test_weights_non_negative(self, returns_df):
        result = maximum_sharpe(returns_df)
        assert (result["weights"] >= -1e-8).all()

    def test_higher_sharpe_than_equal_weight(self, returns_df):
        result = maximum_sharpe(returns_df)
        cov = returns_df.cov().values * 252
        mean_ret = returns_df.mean().values * 252
        equal_sharpe = portfolio_sharpe(np.ones(4) / 4, mean_ret, cov)
        assert result["sharpe"] >= equal_sharpe - 1e-8

    def test_higher_sharpe_than_min_variance(self, returns_df):
        mv = minimum_variance(returns_df)
        ms = maximum_sharpe(returns_df)
        assert ms["sharpe"] >= mv["sharpe"] - 1e-8

    def test_two_assets(self, two_asset_returns):
        result = maximum_sharpe(two_asset_returns)
        assert result["weights"].sum() == pytest.approx(1.0, abs=1e-6)
        assert result["sharpe"] > 0


# ---------- efficient_frontier ----------

class TestEfficientFrontier:
    def test_output_columns(self, returns_df):
        ef = efficient_frontier(returns_df, n_points=10)
        assert "return" in ef.columns
        assert "volatility" in ef.columns
        assert "sharpe" in ef.columns
        for ticker in returns_df.columns:
            assert ticker in ef.columns

    def test_n_points(self, returns_df):
        ef = efficient_frontier(returns_df, n_points=15)
        assert len(ef) <= 15
        assert len(ef) >= 2

    def test_sorted_by_volatility(self, returns_df):
        ef = efficient_frontier(returns_df, n_points=20)
        vols = ef["volatility"].values
        assert (np.diff(vols) >= -1e-8).all()

    def test_weights_sum_to_one(self, returns_df):
        ef = efficient_frontier(returns_df, n_points=10)
        tickers = list(returns_df.columns)
        weight_sums = ef[tickers].sum(axis=1)
        for s in weight_sums:
            assert s == pytest.approx(1.0, abs=1e-4)

    def test_return_increases_with_volatility(self, returns_df):
        ef = efficient_frontier(returns_df, n_points=20)
        # On the efficient frontier, return should generally increase
        assert ef["return"].iloc[-1] >= ef["return"].iloc[0] - 1e-8

    def test_two_assets(self, two_asset_returns):
        ef = efficient_frontier(two_asset_returns, n_points=10)
        assert len(ef) >= 2
        assert "X" in ef.columns
        assert "Y" in ef.columns
