"""Portfolio optimization using Modern Portfolio Theory."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _annualize(mean_ret: np.ndarray, cov: np.ndarray, periods_per_year: int):
    """Return annualized mean returns and covariance matrix."""
    return mean_ret * periods_per_year, cov * periods_per_year


def portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    """Compute expected portfolio return.

    Parameters
    ----------
    weights : np.ndarray
        Asset weight vector (sums to 1).
    mean_returns : np.ndarray
        Annualized mean return per asset.

    Returns
    -------
    float
        Expected portfolio return.
    """
    return float(weights @ mean_returns)


def portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    """Compute portfolio volatility (standard deviation).

    Parameters
    ----------
    weights : np.ndarray
        Asset weight vector (sums to 1).
    cov_matrix : np.ndarray
        Annualized covariance matrix.

    Returns
    -------
    float
        Portfolio standard deviation.
    """
    return float(np.sqrt(weights @ cov_matrix @ weights))


def portfolio_sharpe(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.0,
) -> float:
    """Compute portfolio Sharpe ratio.

    Parameters
    ----------
    weights : np.ndarray
        Asset weight vector.
    mean_returns : np.ndarray
        Annualized mean return per asset.
    cov_matrix : np.ndarray
        Annualized covariance matrix.
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).

    Returns
    -------
    float
        Portfolio Sharpe ratio.
    """
    ret = portfolio_return(weights, mean_returns)
    vol = portfolio_volatility(weights, cov_matrix)
    if vol == 0:
        return 0.0
    return float((ret - risk_free_rate) / vol)


def minimum_variance(
    returns: pd.DataFrame,
    periods_per_year: int = 252,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict[str, object]:
    """Find the minimum variance portfolio.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns with one column per asset.
    periods_per_year : int
        Trading periods per year (default 252).
    weight_bounds : tuple[float, float]
        (min, max) weight per asset (default long-only: 0–1).

    Returns
    -------
    dict
        Keys: weights (np.ndarray), return (float),
        volatility (float), sharpe (float), tickers (list[str]).
    """
    n = returns.shape[1]
    mean_ret, cov = _annualize(
        returns.mean().values, returns.cov().values, periods_per_year,
    )

    result = minimize(
        fun=portfolio_volatility,
        x0=np.ones(n) / n,
        args=(cov,),
        method="SLSQP",
        bounds=[weight_bounds] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
    )

    w = result.x
    return {
        "weights": w,
        "return": portfolio_return(w, mean_ret),
        "volatility": portfolio_volatility(w, cov),
        "sharpe": portfolio_sharpe(w, mean_ret, cov),
        "tickers": list(returns.columns),
    }


def maximum_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
) -> dict[str, object]:
    """Find the maximum Sharpe ratio portfolio.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns with one column per asset.
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).
    periods_per_year : int
        Trading periods per year (default 252).
    weight_bounds : tuple[float, float]
        (min, max) weight per asset (default long-only: 0–1).

    Returns
    -------
    dict
        Keys: weights (np.ndarray), return (float),
        volatility (float), sharpe (float), tickers (list[str]).
    """
    n = returns.shape[1]
    mean_ret, cov = _annualize(
        returns.mean().values, returns.cov().values, periods_per_year,
    )

    def neg_sharpe(w):
        return -portfolio_sharpe(w, mean_ret, cov, risk_free_rate)

    result = minimize(
        fun=neg_sharpe,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[weight_bounds] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
    )

    w = result.x
    return {
        "weights": w,
        "return": portfolio_return(w, mean_ret),
        "volatility": portfolio_volatility(w, cov),
        "sharpe": portfolio_sharpe(w, mean_ret, cov, risk_free_rate),
        "tickers": list(returns.columns),
    }


def efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 50,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    weight_bounds: tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    """Compute the efficient frontier as a set of optimal portfolios.

    Generate portfolios that minimize volatility for a range of target
    returns between the minimum variance and maximum return portfolios.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily returns with one column per asset.
    n_points : int
        Number of points on the frontier (default 50).
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).
    periods_per_year : int
        Trading periods per year (default 252).
    weight_bounds : tuple[float, float]
        (min, max) weight per asset (default long-only: 0–1).

    Returns
    -------
    pd.DataFrame
        Columns: return, volatility, sharpe, and one column per asset
        with weights. Rows are sorted by volatility.
    """
    n = returns.shape[1]
    tickers = list(returns.columns)
    mean_ret, cov = _annualize(
        returns.mean().values, returns.cov().values, periods_per_year,
    )

    # Determine return range from min-variance to max single-asset return
    mv = minimum_variance(returns, periods_per_year, weight_bounds)
    min_ret = mv["return"]
    max_ret = float(mean_ret.max())

    target_returns = np.linspace(min_ret, max_ret, n_points)
    records = []

    for target in target_returns:
        constraints = [
            {"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "eq", "fun": lambda w, t=target: portfolio_return(w, mean_ret) - t},
        ]

        result = minimize(
            fun=portfolio_volatility,
            x0=np.ones(n) / n,
            args=(cov,),
            method="SLSQP",
            bounds=[weight_bounds] * n,
            constraints=constraints,
        )

        if result.success:
            w = result.x
            vol = portfolio_volatility(w, cov)
            sharpe = portfolio_sharpe(w, mean_ret, cov, risk_free_rate)
            row = {"return": target, "volatility": vol, "sharpe": sharpe}
            for ticker, weight in zip(tickers, w):
                row[ticker] = weight
            records.append(row)

    frontier = pd.DataFrame(records)
    return frontier.sort_values("volatility").reset_index(drop=True)
