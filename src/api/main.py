"""FastAPI REST API for stock analysis."""

import math
import re
from datetime import date

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.ingestion.fetch import fetch_ticker
from src.features.indicators import add_all_indicators
from src.models.lstm import (
    SequenceDataset, StockLSTM, train_model, predict, device,
)
from src.portfolio.metrics import summary as risk_summary
from src.portfolio.optimization import minimum_variance, maximum_sharpe

app = FastAPI(
    title="Stock Analysis API",
    description="LSTM-based stock prediction with risk metrics and portfolio optimization.",
)

TICKER_PATTERN = re.compile(r"^[A-Za-z0-9\^][A-Za-z0-9._]{0,19}$")

FEATURE_COLS = [
    "Log_Return", "Simple_Return", "Volume_Change", "Range_Pct",
    "RSI_14",
    "MACD", "MACD_Signal", "MACD_Histogram",
    "SMA_20", "SMA_50", "EMA_12", "EMA_26",
    "BB_Upper", "BB_Middle", "BB_Lower",
]

TRAIN_END = "2020-01-01"
VAL_END = "2023-01-01"


def _sanitize(obj):
    """Replace NaN/inf with None and numpy types with Python natives."""
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        obj = float(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


@app.get("/health")
def health():
    """Return API health status."""
    return {"status": "ok", "device": str(device)}


@app.get("/analyze/{ticker}")
def analyze(
    ticker: str = Path(
        ..., description="Yahoo Finance ticker symbol (e.g. PETR4.SA, ^BVSP)",
    ),
    start: str = Query("2015-01-01", description="Start date (YYYY-MM-DD)"),
    end: str | None = Query(None, description="End date (YYYY-MM-DD). Defaults to today."),
    seq_len: int = Query(30, ge=5, le=120, description="LSTM lookback window in days"),
    epochs: int = Query(50, ge=1, le=200, description="Training epochs"),
    hidden_size: int = Query(64, ge=8, le=512, description="LSTM hidden units"),
):
    """Run the full analysis pipeline for a single ticker.

    Fetch data, compute indicators, preprocess, train LSTM, predict,
    calculate risk metrics, and optimize portfolio.
    """
    if not TICKER_PATTERN.match(ticker):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Invalid ticker format: '{ticker}'. "
                "Use alphanumeric characters, dots, or ^ (e.g. PETR4.SA, ^BVSP)."
            ),
        )

    if end is None:
        end = str(date.today())

    try:
        result = run_pipeline(
            ticker=ticker,
            start=start,
            end=end,
            seq_len=seq_len,
            epochs=epochs,
            hidden_size=hidden_size,
        )
        return _sanitize(result)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


def run_pipeline(
    ticker: str,
    start: str,
    end: str,
    seq_len: int = 30,
    epochs: int = 50,
    hidden_size: int = 64,
) -> dict:
    """Execute the full analysis pipeline for a single ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.
    start : str
        Start date (YYYY-MM-DD).
    end : str
        End date (YYYY-MM-DD).
    seq_len : int
        LSTM sequence length (default 30).
    epochs : int
        Training epochs (default 50).
    hidden_size : int
        LSTM hidden units (default 64).

    Returns
    -------
    dict
        Analysis results with prediction metrics, risk metrics,
        and portfolio optimization.
    """
    # --- 1. Fetch data ---
    df = fetch_ticker(ticker, start=start, end=end)

    # --- 2. Technical indicators ---
    df = add_all_indicators(df)

    # --- 3. Feature engineering ---
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Simple_Return"] = df["Close"].pct_change()
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Range_Pct"] = (df["High"] - df["Low"]) / df["Close"]

    # Replace inf/-inf with NaN (e.g. Volume_Change when prev volume is 0)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # --- 4. Target: next-day log return ---
    df["Target"] = df["Log_Return"].shift(-1)

    # --- 5. Drop NaN (indicator warmup + target) ---
    df = df.dropna()

    # --- 6. Train / Validation / Test split ---
    train_df = df.loc[df.index < TRAIN_END]
    val_df = df.loc[(df.index >= TRAIN_END) & (df.index < VAL_END)]
    test_df = df.loc[df.index >= VAL_END]

    min_rows = seq_len + 10
    if len(train_df) < min_rows:
        raise ValueError(
            f"Insufficient training data for '{ticker}': "
            f"{len(train_df)} rows (need at least {min_rows})"
        )
    if len(val_df) < min_rows:
        raise ValueError(
            f"Insufficient validation data for '{ticker}': "
            f"{len(val_df)} rows (need at least {min_rows})"
        )
    if len(test_df) < min_rows:
        raise ValueError(
            f"Insufficient test data for '{ticker}': "
            f"{len(test_df)} rows (need at least {min_rows})"
        )

    # --- 7. Normalize (fit on train only) ---
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURE_COLS])

    splits = {}
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        features = scaler.transform(split_df[FEATURE_COLS])
        target = split_df["Target"].values
        arr = np.column_stack([target, features]).astype(np.float32)
        splits[name] = {"data": arr, "dates": split_df.index}

    # --- 8. Train LSTM ---
    input_size = splits["train"]["data"].shape[1]
    pin = device.type == "cuda"

    train_loader = DataLoader(
        SequenceDataset(splits["train"]["data"], seq_len, target_col=0),
        batch_size=32, shuffle=False, pin_memory=pin,
    )
    val_loader = DataLoader(
        SequenceDataset(splits["val"]["data"], seq_len, target_col=0),
        batch_size=32, shuffle=False, pin_memory=pin,
    )

    model = StockLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
    )
    history = train_model(model, train_loader, val_loader, epochs=epochs)

    # --- 9. Predict on test set ---
    test_data = splits["test"]["data"]
    test_dates = splits["test"]["dates"]

    preds = predict(model, test_data, seq_len)
    actual = test_data[seq_len:, 0]
    pred_dates = test_dates[seq_len:]

    # --- 10. Prediction error metrics ---
    rmse = float(np.sqrt(np.mean((preds - actual) ** 2)))
    mae = float(np.mean(np.abs(preds - actual)))
    direction_acc = float(np.mean(np.sign(preds) == np.sign(actual)))
    correlation = float(np.corrcoef(preds, actual)[0, 1])

    # --- 11. Trading strategy: long when predicted return > 0, flat otherwise ---
    actual_simple = np.expm1(actual)
    signal = (preds > 0).astype(float)
    strategy_ret = pd.Series(signal * actual_simple, index=pred_dates)
    buyhold_ret = pd.Series(actual_simple, index=pred_dates)

    # --- 12. Risk metrics ---
    strategy_metrics = risk_summary(strategy_ret)
    buyhold_metrics = risk_summary(buyhold_ret)

    # --- 13. Portfolio optimization: LSTM strategy vs buy-and-hold ---
    port_df = pd.DataFrame({
        "LSTM_Strategy": strategy_ret.values,
        "Buy_Hold": buyhold_ret.values,
    }, index=pred_dates)

    mv = minimum_variance(port_df)
    ms = maximum_sharpe(port_df)

    # --- 14. Build response ---
    return {
        "ticker": ticker,
        "metadata": {
            "test_start": str(pred_dates.min().date()),
            "test_end": str(pred_dates.max().date()),
            "test_samples": int(len(preds)),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "device": str(device),
            "epochs": epochs,
            "seq_len": seq_len,
            "hidden_size": hidden_size,
            "final_train_loss": float(history["train_loss"][-1]),
            "final_val_loss": float(history["val_loss"][-1]),
        },
        "prediction_metrics": {
            "rmse": rmse,
            "mae": mae,
            "directional_accuracy": direction_acc,
            "correlation": correlation,
        },
        "risk_metrics": {
            "strategy": strategy_metrics,
            "buy_and_hold": buyhold_metrics,
        },
        "portfolio_optimization": {
            "minimum_variance": {
                "weights": {
                    t: float(w) for t, w in zip(mv["tickers"], mv["weights"])
                },
                "expected_return": float(mv["return"]),
                "volatility": float(mv["volatility"]),
                "sharpe": float(mv["sharpe"]),
            },
            "maximum_sharpe": {
                "weights": {
                    t: float(w) for t, w in zip(ms["tickers"], ms["weights"])
                },
                "expected_return": float(ms["return"]),
                "volatility": float(ms["volatility"]),
                "sharpe": float(ms["sharpe"]),
            },
        },
    }
