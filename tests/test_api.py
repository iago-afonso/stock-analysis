"""Tests for the stock analysis API."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, run_pipeline


@pytest.fixture
def client():
    """Return a FastAPI TestClient."""
    return TestClient(app)


SAMPLE_RESULT = {
    "ticker": "PETR4.SA",
    "metadata": {
        "test_start": "2023-02-15",
        "test_end": "2025-12-30",
        "test_samples": 700,
        "train_samples": 1000,
        "val_samples": 500,
        "device": "cpu",
        "epochs": 50,
        "seq_len": 30,
        "hidden_size": 64,
        "final_train_loss": 0.0005,
        "final_val_loss": 0.0006,
    },
    "prediction_metrics": {
        "rmse": 0.025,
        "mae": 0.018,
        "directional_accuracy": 0.52,
        "correlation": 0.08,
    },
    "risk_metrics": {
        "strategy": {
            "sharpe": 0.8,
            "sortino": 1.2,
            "max_drawdown": -0.15,
            "cvar_95": -0.025,
            "annualized_return": 0.12,
            "annualized_volatility": 0.15,
        },
        "buy_and_hold": {
            "sharpe": 0.5,
            "sortino": 0.7,
            "max_drawdown": -0.25,
            "cvar_95": -0.035,
            "annualized_return": 0.08,
            "annualized_volatility": 0.20,
        },
    },
    "portfolio_optimization": {
        "minimum_variance": {
            "weights": {"LSTM_Strategy": 0.6, "Buy_Hold": 0.4},
            "expected_return": 0.10,
            "volatility": 0.12,
            "sharpe": 0.83,
        },
        "maximum_sharpe": {
            "weights": {"LSTM_Strategy": 0.8, "Buy_Hold": 0.2},
            "expected_return": 0.11,
            "volatility": 0.13,
            "sharpe": 0.85,
        },
    },
}


# ---------- Health Check ----------

class TestHealthCheck:
    def test_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_returns_ok_status(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_includes_device(self, client):
        data = client.get("/health").json()
        assert "device" in data


# ---------- Analyze — Valid Ticker ----------

class TestAnalyzeValidTicker:
    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_returns_200(self, mock_pipeline, client):
        response = client.get("/analyze/PETR4.SA")
        assert response.status_code == 200

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_response_has_required_keys(self, mock_pipeline, client):
        data = client.get("/analyze/PETR4.SA").json()
        assert "ticker" in data
        assert "metadata" in data
        assert "prediction_metrics" in data
        assert "risk_metrics" in data
        assert "portfolio_optimization" in data

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_ticker_echoed_in_response(self, mock_pipeline, client):
        data = client.get("/analyze/PETR4.SA").json()
        assert data["ticker"] == "PETR4.SA"

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_prediction_metrics_keys(self, mock_pipeline, client):
        pm = client.get("/analyze/PETR4.SA").json()["prediction_metrics"]
        for key in ["rmse", "mae", "directional_accuracy", "correlation"]:
            assert key in pm

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_risk_metrics_structure(self, mock_pipeline, client):
        rm = client.get("/analyze/PETR4.SA").json()["risk_metrics"]
        for approach in ["strategy", "buy_and_hold"]:
            assert approach in rm
            for key in ["sharpe", "sortino", "max_drawdown", "cvar_95",
                        "annualized_return", "annualized_volatility"]:
                assert key in rm[approach]

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_portfolio_optimization_structure(self, mock_pipeline, client):
        po = client.get("/analyze/PETR4.SA").json()["portfolio_optimization"]
        for opt_type in ["minimum_variance", "maximum_sharpe"]:
            assert opt_type in po
            assert "weights" in po[opt_type]
            assert "expected_return" in po[opt_type]
            assert "volatility" in po[opt_type]
            assert "sharpe" in po[opt_type]

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_passes_default_query_params(self, mock_pipeline, client):
        client.get("/analyze/PETR4.SA")
        call_kwargs = mock_pipeline.call_args.kwargs
        assert call_kwargs["ticker"] == "PETR4.SA"
        assert call_kwargs["start"] == "2015-01-01"
        assert call_kwargs["seq_len"] == 30
        assert call_kwargs["epochs"] == 50
        assert call_kwargs["hidden_size"] == 64

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_passes_custom_query_params(self, mock_pipeline, client):
        client.get("/analyze/VALE3.SA?start=2016-01-01&end=2025-06-30&epochs=20&seq_len=15&hidden_size=32")
        mock_pipeline.assert_called_once_with(
            ticker="VALE3.SA",
            start="2016-01-01",
            end="2025-06-30",
            seq_len=15,
            epochs=20,
            hidden_size=32,
        )

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_accepts_benchmark_ticker(self, mock_pipeline, client):
        """Tickers starting with ^ (e.g. ^BVSP) are valid."""
        response = client.get("/analyze/^BVSP")
        assert response.status_code == 200

    @patch("src.api.main.run_pipeline", return_value=SAMPLE_RESULT)
    def test_accepts_us_ticker(self, mock_pipeline, client):
        response = client.get("/analyze/AAPL")
        assert response.status_code == 200


# ---------- Analyze — Invalid Ticker ----------

class TestAnalyzeInvalidTicker:
    def test_special_characters_rejected(self, client):
        response = client.get("/analyze/PETR4$SA")
        assert response.status_code == 422
        assert "Invalid ticker format" in response.json()["detail"]

    def test_semicolon_rejected(self, client):
        response = client.get("/analyze/PETR4;DROP")
        assert response.status_code == 422

    def test_slash_rejected(self, client):
        # Encoded slash is treated as path separator by Starlette → 404
        response = client.get("/analyze/PETR4%2FSA")
        assert response.status_code in (404, 422)

    def test_too_long_rejected(self, client):
        long_ticker = "A" * 25
        response = client.get(f"/analyze/{long_ticker}")
        assert response.status_code == 422

    def test_exclamation_mark_rejected(self, client):
        response = client.get("/analyze/BAD!")
        assert response.status_code == 422

    @pytest.mark.parametrize("invalid", [
        "PETR4@SA", "TE ST", "A+B", "X&Y", "T(1)",
    ])
    def test_various_invalid_formats(self, client, invalid):
        response = client.get(f"/analyze/{invalid}")
        assert response.status_code == 422

    def test_query_param_validation_seq_len_too_small(self, client):
        response = client.get("/analyze/PETR4.SA?seq_len=2")
        assert response.status_code == 422

    def test_query_param_validation_epochs_too_large(self, client):
        response = client.get("/analyze/PETR4.SA?epochs=500")
        assert response.status_code == 422


# ---------- Analyze — Error Handling ----------

class TestAnalyzeErrorHandling:
    @patch("src.api.main.run_pipeline", side_effect=ValueError("No data returned by yfinance for 'XXXX.SA'"))
    def test_ticker_not_found_returns_404(self, mock_pipeline, client):
        response = client.get("/analyze/XXXX.SA")
        assert response.status_code == 404
        assert "No data returned" in response.json()["detail"]

    @patch("src.api.main.run_pipeline", side_effect=ValueError("Insufficient training data"))
    def test_insufficient_data_returns_404(self, mock_pipeline, client):
        response = client.get("/analyze/PETR4.SA")
        assert response.status_code == 404
        assert "Insufficient" in response.json()["detail"]

    @patch("src.api.main.run_pipeline", side_effect=RuntimeError("CUDA out of memory"))
    def test_runtime_error_returns_500(self, mock_pipeline, client):
        response = client.get("/analyze/PETR4.SA")
        assert response.status_code == 500
        assert "CUDA out of memory" in response.json()["detail"]

    @patch("src.api.main.run_pipeline", side_effect=Exception("Unexpected failure"))
    def test_generic_error_returns_500(self, mock_pipeline, client):
        response = client.get("/analyze/PETR4.SA")
        assert response.status_code == 500
        assert "Unexpected failure" in response.json()["detail"]


# ---------- Sanitize Helper ----------

class TestSanitize:
    def test_nan_becomes_none(self):
        from src.api.main import _sanitize
        assert _sanitize(float("nan")) is None

    def test_inf_becomes_none(self):
        from src.api.main import _sanitize
        assert _sanitize(float("inf")) is None

    def test_normal_float_unchanged(self):
        from src.api.main import _sanitize
        assert _sanitize(3.14) == 3.14

    def test_nested_dict_sanitized(self):
        from src.api.main import _sanitize
        result = _sanitize({"a": float("nan"), "b": {"c": float("inf"), "d": 1.0}})
        assert result == {"a": None, "b": {"c": None, "d": 1.0}}

    def test_numpy_float_converted(self):
        import numpy as np
        from src.api.main import _sanitize
        assert isinstance(_sanitize(np.float64(3.14)), float)
