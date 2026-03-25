"""Portfolio risk and performance metrics."""

import numpy as np
import pandas as pd


def sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Compute the annualized Sharpe ratio.

    Parameters
    ----------
    returns : pd.Series
        Period (daily) simple or log returns.
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).
    periods_per_year : int
        Trading periods per year (default 252).

    Returns
    -------
    float
        Annualized Sharpe ratio.
    """
    excess = returns - risk_free_rate / periods_per_year
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Compute the annualized Sortino ratio.

    Use only downside deviation (negative excess returns) as the
    risk denominator.

    Parameters
    ----------
    returns : pd.Series
        Period (daily) simple or log returns.
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).
    periods_per_year : int
        Trading periods per year (default 252).

    Returns
    -------
    float
        Annualized Sortino ratio.
    """
    excess = returns - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return np.inf if excess.mean() > 0 else 0.0
    downside_std = np.sqrt((downside ** 2).mean())
    return float(excess.mean() / downside_std * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Compute the maximum drawdown from a returns series.

    Parameters
    ----------
    returns : pd.Series
        Period (daily) simple returns.

    Returns
    -------
    float
        Maximum drawdown as a negative decimal (e.g. -0.25 for 25%).
    """
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdowns = cumulative / running_max - 1
    return float(drawdowns.min())


def cvar(
    returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """Compute Conditional Value-at-Risk (Expected Shortfall).

    Return the mean of returns that fall below the VaR threshold at the
    given confidence level.

    Parameters
    ----------
    returns : pd.Series
        Period (daily) simple or log returns.
    confidence : float
        Confidence level (default 0.95).

    Returns
    -------
    float
        CVaR as a negative decimal.
    """
    var_threshold = returns.quantile(1 - confidence)
    tail = returns[returns <= var_threshold]
    if len(tail) == 0:
        return float(var_threshold)
    return float(tail.mean())


def summary(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Compute all risk metrics in a single pass.

    Parameters
    ----------
    returns : pd.Series
        Period (daily) simple returns.
    risk_free_rate : float
        Annualized risk-free rate (default 0.0).
    periods_per_year : int
        Trading periods per year (default 252).

    Returns
    -------
    dict[str, float]
        Keys: sharpe, sortino, max_drawdown, cvar_95,
        annualized_return, annualized_volatility.
    """
    total_return = (1 + returns).prod()
    n_years = len(returns) / periods_per_year
    ann_return = total_return ** (1 / n_years) - 1 if n_years > 0 else 0.0
    ann_vol = returns.std() * np.sqrt(periods_per_year)

    return {
        "sharpe": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "sortino": sortino_ratio(returns, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(returns),
        "cvar_95": cvar(returns, 0.95),
        "annualized_return": float(ann_return),
        "annualized_volatility": float(ann_vol),
    }
