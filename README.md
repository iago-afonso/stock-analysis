# Stock Portfolio Analysis & Prediction

End-to-end quantitative stock analysis system combining **LSTM deep learning**, **technical indicators**, **risk metrics**, and **Modern Portfolio Theory** optimization — served through a REST API.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA_12.1-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green)
![Tests](https://img.shields.io/badge/Tests-60%2B_passing-brightgreen)

---

## Overview

This project builds a full **data science pipeline** for stock market analysis:

1. **Data Ingestion** — Automated download and smart caching from Yahoo Finance
2. **Feature Engineering** — 11 technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, etc.)
3. **Deep Learning** — 2-layer LSTM trained on GPU to predict next-day stock returns
4. **Trading Strategy** — Signal generation based on model predictions (long/flat)
5. **Risk Analysis** — Sharpe, Sortino, Max Drawdown, CVaR(95%), annualized return/volatility
6. **Portfolio Optimization** — Minimum Variance and Maximum Sharpe portfolios via scipy
7. **REST API** — Single endpoint that runs the entire pipeline for any ticker

---

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  Yahoo       │────▶│  Feature          │────▶│  LSTM Model  │
│  Finance     │     │  Engineering      │     │  (PyTorch)   │
│  (yfinance)  │     │  11 indicators    │     │  2 layers    │
└──────────────┘     └──────────────────┘     └──────┬───────┘
                                                      │
                                                      ▼
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  REST API    │◀────│  Portfolio        │◀────│  Risk        │
│  (FastAPI)   │     │  Optimization     │     │  Metrics     │
│  /analyze    │     │  (MPT)           │     │  6 measures  │
└──────────────┘     └──────────────────┘     └──────────────┘
```

---

## Project Structure

```
├── src/
│   ├── ingestion/       # Data download with smart local caching
│   │   └── fetch.py
│   ├── features/        # Technical indicators (SMA, EMA, RSI, MACD, Bollinger, ...)
│   │   └── indicators.py
│   ├── models/          # LSTM neural network for return prediction
│   │   └── lstm.py
│   ├── portfolio/       # Risk metrics + Mean-Variance optimization
│   │   ├── metrics.py
│   │   └── optimization.py
│   └── api/             # FastAPI REST endpoint
│       └── main.py
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb # Feature engineering & data pipeline
│   └── 03_analysis.ipynb      # Model training & evaluation
├── tests/               # 60+ tests (pytest)
├── data/
│   ├── raw/             # Cached OHLCV data (CSV)
│   └── processed/       # Scaled arrays (.npz) + scalers (.joblib)
└── environment.yml      # Conda environment (single source of truth)
```

---

## Key Features

### Technical Indicators
| Indicator | Description |
|-----------|-------------|
| SMA (20, 50) | Simple Moving Averages |
| EMA (12, 26) | Exponential Moving Averages |
| RSI (14) | Relative Strength Index |
| MACD | MACD line, Signal line, Histogram |
| Bollinger Bands | Upper, Middle, Lower (±2σ) |
| Volume Change | Daily volume variation (%) |
| Range Pct | Intraday range / Close |

### LSTM Model
- **Architecture**: Input → LSTM (2 layers, 64 hidden units, dropout 0.2) → FC → scalar output
- **Target**: Next-day log return prediction
- **Sequence length**: 30 days (configurable 5–120)
- **Training**: Adam optimizer, MSE loss, GPU-accelerated (CUDA 12.1)
- **Evaluation**: RMSE, MAE, directional accuracy, correlation

### Risk Metrics
| Metric | Description |
|--------|-------------|
| Sharpe Ratio | Risk-adjusted return (annualized) |
| Sortino Ratio | Downside risk-adjusted return |
| Max Drawdown | Worst peak-to-trough decline |
| CVaR (95%) | Expected shortfall in worst 5% of days |
| Annualized Return | Geometric annual return |
| Annualized Volatility | Annualized standard deviation |

### Portfolio Optimization (Modern Portfolio Theory)
- **Minimum Variance Portfolio** — Lowest volatility allocation
- **Maximum Sharpe Portfolio** — Best risk-adjusted return allocation
- **Efficient Frontier** — 50-point curve of optimal portfolios
- Constraints: long-only, fully invested (weights sum to 1)

---

## API

The FastAPI endpoint runs the **complete pipeline** — from data download to portfolio optimization — in a single request.

```
GET /analyze/{ticker}?start=2015-01-01&end=2025-12-31&seq_len=30&epochs=50&hidden_size=64
```

**Response includes**:
- Training metadata (samples, device, loss history)
- Prediction metrics (RMSE, MAE, directional accuracy)
- Risk metrics for LSTM strategy vs. buy-and-hold
- Portfolio optimization results (min-variance, max-Sharpe)

```bash
# Health check
curl http://localhost:8000/health

# Full analysis for Petrobras
curl http://localhost:8000/analyze/PETR4.SA

# Interactive docs
open http://localhost:8000/docs
```

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_eda.ipynb` | Price history, return distributions, QQ-plots, correlation analysis, rolling volatility, seasonality patterns |
| `02_preprocessing.ipynb` | Feature engineering, train/val/test split (pre-2020 / 2020–2022 / 2023+), StandardScaler fitting, data export |
| `03_analysis.ipynb` | LSTM training, predictions, strategy backtest, risk comparison |

**Data leakage prevention**: Scaler is fit exclusively on training data and applied to validation/test sets.

---

## Getting Started

### Prerequisites
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda
- NVIDIA GPU with CUDA 12.1 (optional — falls back to CPU)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/stock-analysis.git
cd stock-analysis

# Create conda environment
conda env create -f environment.yml
conda activate stocks-env

# Verify GPU (optional)
python -c "import torch; print(torch.cuda.is_available())"
```

### Usage

```bash
# Run the API
uvicorn src.api.main:app --reload

# Run all tests
pytest tests/ -v

# Launch notebooks
jupyter lab
```

---

## Testing

60+ tests covering every module:

```bash
pytest tests/ -v
```

| Test File | Coverage |
|-----------|----------|
| `test_fetch.py` | Data ingestion, caching, edge cases |
| `test_indicators.py` | All 11 indicators, warmup periods, manual verification |
| `test_lstm.py` | Dataset, model architecture, training loop, predictions |
| `test_metrics.py` | All 6 risk metrics, edge cases, consistency |
| `test_optimization.py` | Portfolio math, constraints, frontier generation |
| `test_api.py` | Endpoints, validation, error handling, serialization |

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Data** | yfinance, pandas, numpy, pandas-datareader |
| **Analysis** | scipy, statsmodels, scikit-learn |
| **Deep Learning** | PyTorch (CUDA 12.1) |
| **Visualization** | matplotlib, seaborn, plotly |
| **API** | FastAPI, uvicorn |
| **Testing** | pytest |
| **Environment** | Conda, Python 3.11 |

---

## Methodology

- **Returns**: Log returns for modeling (normality), simple returns for reporting
- **Train/Val/Test Split**: Chronological — train < 2020 | val 2020–2022 | test 2023+
- **Benchmarks**: IBOV (^BVSP), Buy-and-Hold
- **Annualization**: 252 trading days/year
- **Optimization**: SLSQP solver with equality and bound constraints

---

## Development

This project was developed with the assistance of [Claude Code](https://claude.ai/code) for accelerated development and code review.
