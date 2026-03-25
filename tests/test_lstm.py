"""Tests for the LSTM stock prediction model."""

import numpy as np
import pandas as pd
import torch
import pytest

from src.models.lstm import (
    SequenceDataset,
    StockLSTM,
    create_dataloaders,
    train_model,
    predict,
    device,
)


@pytest.fixture
def sample_data():
    """Return a synthetic time series array (200 timesteps, 3 features)."""
    np.random.seed(42)
    n = 200
    trend = np.linspace(100, 120, n)
    noise = np.random.normal(0, 1, size=(n, 3))
    data = noise + trend[:, None]
    return data.astype(np.float32)


@pytest.fixture
def small_data():
    """Return a minimal time series for fast training tests."""
    np.random.seed(0)
    n = 80
    trend = np.linspace(50, 60, n)
    noise = np.random.normal(0, 0.5, size=(n, 2))
    data = noise + trend[:, None]
    return data.astype(np.float32)


SEQ_LEN = 10


# ---------- SequenceDataset ----------

class TestSequenceDataset:
    def test_length(self, sample_data):
        ds = SequenceDataset(sample_data, SEQ_LEN)
        assert len(ds) == len(sample_data) - SEQ_LEN

    def test_item_shapes(self, sample_data):
        ds = SequenceDataset(sample_data, SEQ_LEN)
        x, y = ds[0]
        assert x.shape == (SEQ_LEN, sample_data.shape[1])
        assert y.shape == ()

    def test_target_col(self, sample_data):
        ds = SequenceDataset(sample_data, SEQ_LEN, target_col=2)
        _, y = ds[0]
        expected = torch.tensor(sample_data[SEQ_LEN, 2], dtype=torch.float32)
        assert y == pytest.approx(expected.item())

    def test_dtype_float32(self, sample_data):
        ds = SequenceDataset(sample_data, SEQ_LEN)
        x, y = ds[0]
        assert x.dtype == torch.float32
        assert y.dtype == torch.float32

    def test_sequential_windows(self, sample_data):
        ds = SequenceDataset(sample_data, SEQ_LEN)
        x0, _ = ds[0]
        x1, _ = ds[1]
        # Second window shifts by 1
        torch.testing.assert_close(x0[1:], x1[:-1])


# ---------- StockLSTM ----------

class TestStockLSTM:
    def test_output_shape(self):
        model = StockLSTM(input_size=3)
        x = torch.randn(4, SEQ_LEN, 3)
        out = model(x)
        assert out.shape == (4,)

    def test_single_sample(self):
        model = StockLSTM(input_size=2)
        x = torch.randn(1, SEQ_LEN, 2)
        out = model(x)
        assert out.shape == (1,)

    def test_single_layer_no_dropout_error(self):
        model = StockLSTM(input_size=1, num_layers=1, dropout=0.5)
        x = torch.randn(2, SEQ_LEN, 1)
        out = model(x)
        assert out.shape == (2,)

    def test_custom_hidden_size(self):
        model = StockLSTM(input_size=3, hidden_size=128, num_layers=3)
        assert model.hidden_size == 128
        assert model.num_layers == 3

    def test_parameters_exist(self):
        model = StockLSTM(input_size=2)
        params = list(model.parameters())
        assert len(params) > 0
        assert all(p.requires_grad for p in params)

    def test_moves_to_device(self):
        model = StockLSTM(input_size=2).to(device)
        first_param = next(model.parameters())
        assert first_param.device.type == device.type


# ---------- create_dataloaders ----------

class TestCreateDataloaders:
    def test_returns_two_loaders(self, sample_data):
        train_loader, val_loader = create_dataloaders(sample_data, SEQ_LEN)
        assert train_loader is not None
        assert val_loader is not None

    def test_train_val_split_sizes(self, sample_data):
        train_loader, val_loader = create_dataloaders(
            sample_data, SEQ_LEN, train_ratio=0.8,
        )
        train_samples = len(train_loader.dataset)
        val_samples = len(val_loader.dataset)
        split = int(len(sample_data) * 0.8)
        assert train_samples == split - SEQ_LEN
        assert val_samples == (len(sample_data) - split) - SEQ_LEN

    def test_batch_shapes(self, sample_data):
        train_loader, _ = create_dataloaders(
            sample_data, SEQ_LEN, batch_size=16,
        )
        x_batch, y_batch = next(iter(train_loader))
        assert x_batch.shape == (16, SEQ_LEN, sample_data.shape[1])
        assert y_batch.shape == (16,)

    def test_custom_batch_size(self, sample_data):
        train_loader, _ = create_dataloaders(
            sample_data, SEQ_LEN, batch_size=8,
        )
        x_batch, _ = next(iter(train_loader))
        assert x_batch.shape[0] == 8


# ---------- train_model ----------

class TestTrainModel:
    def test_returns_history(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        train_loader, val_loader = create_dataloaders(
            small_data, SEQ_LEN, batch_size=16,
        )
        history = train_model(model, train_loader, val_loader, epochs=3, lr=1e-3)
        assert "train_loss" in history
        assert "val_loss" in history
        assert len(history["train_loss"]) == 3
        assert len(history["val_loss"]) == 3

    def test_losses_are_finite(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        train_loader, val_loader = create_dataloaders(
            small_data, SEQ_LEN, batch_size=16,
        )
        history = train_model(model, train_loader, val_loader, epochs=3)
        assert all(np.isfinite(l) for l in history["train_loss"])
        assert all(np.isfinite(l) for l in history["val_loss"])

    def test_loss_decreases(self, small_data):
        # On a simple trend, loss should generally decrease over enough epochs
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=16, num_layers=1)
        train_loader, val_loader = create_dataloaders(
            small_data, SEQ_LEN, batch_size=16,
        )
        history = train_model(model, train_loader, val_loader, epochs=30, lr=1e-2)
        assert history["train_loss"][-1] < history["train_loss"][0]


# ---------- predict ----------

class TestPredict:
    def test_output_length(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        preds = predict(model, small_data, SEQ_LEN)
        assert len(preds) == len(small_data) - SEQ_LEN

    def test_output_is_numpy(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        preds = predict(model, small_data, SEQ_LEN)
        assert isinstance(preds, np.ndarray)

    def test_output_finite(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        preds = predict(model, small_data, SEQ_LEN)
        assert np.all(np.isfinite(preds))

    def test_deterministic(self, small_data):
        model = StockLSTM(input_size=small_data.shape[1], hidden_size=8, num_layers=1)
        preds1 = predict(model, small_data, SEQ_LEN)
        preds2 = predict(model, small_data, SEQ_LEN)
        np.testing.assert_array_equal(preds1, preds2)
