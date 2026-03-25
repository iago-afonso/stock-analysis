"""LSTM model for stock price prediction."""

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SequenceDataset(Dataset):
    """Sliding-window dataset for time series sequences.

    Parameters
    ----------
    data : np.ndarray
        2-D array of shape (timesteps, features).
    sequence_length : int
        Number of past timesteps per input sample.
    target_col : int
        Column index used as the prediction target (default 0).
    """

    def __init__(
        self,
        data: np.ndarray,
        sequence_length: int,
        target_col: int = 0,
    ) -> None:
        self.data = torch.tensor(data, dtype=torch.float32)
        self.sequence_length = sequence_length
        self.target_col = target_col

    def __len__(self) -> int:
        return len(self.data) - self.sequence_length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.sequence_length]
        y = self.data[idx + self.sequence_length, self.target_col]
        return x, y


class StockLSTM(nn.Module):
    """Multi-layer LSTM for single-step stock price prediction.

    Parameters
    ----------
    input_size : int
        Number of input features per timestep.
    hidden_size : int
        Number of LSTM hidden units (default 64).
    num_layers : int
        Number of stacked LSTM layers (default 2).
    dropout : float
        Dropout between LSTM layers (default 0.2). Ignored when
        num_layers == 1.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return predictions.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch, sequence_length, input_size).

        Returns
        -------
        torch.Tensor
            Predictions of shape (batch,).
        """
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.fc(last_hidden).squeeze(-1)


def create_dataloaders(
    data: np.ndarray,
    sequence_length: int,
    target_col: int = 0,
    batch_size: int = 32,
    train_ratio: float = 0.8,
) -> tuple[DataLoader, DataLoader]:
    """Split data chronologically and create train/validation DataLoaders.

    Parameters
    ----------
    data : np.ndarray
        2-D array of shape (timesteps, features).
    sequence_length : int
        Number of past timesteps per input sample.
    target_col : int
        Column index used as the prediction target (default 0).
    batch_size : int
        Batch size (default 32).
    train_ratio : float
        Fraction of data used for training (default 0.8).

    Returns
    -------
    tuple[DataLoader, DataLoader]
        (train_loader, val_loader).
    """
    split = int(len(data) * train_ratio)
    train_ds = SequenceDataset(data[:split], sequence_length, target_col)
    val_ds = SequenceDataset(data[split:], sequence_length, target_col)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, pin_memory=pin,
    )
    return train_loader, val_loader


def train_model(
    model: StockLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 1e-3,
) -> dict[str, list[float]]:
    """Train the LSTM model and return loss history.

    Parameters
    ----------
    model : StockLSTM
        Model instance (will be moved to device automatically).
    train_loader : DataLoader
        Training data loader.
    val_loader : DataLoader
        Validation data loader.
    epochs : int
        Number of training epochs (default 50).
    lr : float
        Learning rate for Adam optimizer (default 1e-3).

    Returns
    -------
    dict[str, list[float]]
        Keys: "train_loss", "val_loss", each a list of per-epoch values.
    """
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        # --- Training ---
        model.train()
        train_losses = []
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # --- Validation ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                preds = model(x_batch)
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())

        history["train_loss"].append(np.mean(train_losses))
        history["val_loss"].append(np.mean(val_losses))

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return history


def predict(
    model: StockLSTM,
    data: np.ndarray,
    sequence_length: int,
) -> np.ndarray:
    """Generate predictions for all valid windows in data.

    Parameters
    ----------
    model : StockLSTM
        Trained model instance.
    data : np.ndarray
        2-D array of shape (timesteps, features).
    sequence_length : int
        Number of past timesteps per input sample.

    Returns
    -------
    np.ndarray
        1-D array of predictions, length = len(data) - sequence_length.
    """
    model.to(device)
    model.eval()

    dataset = SequenceDataset(data, sequence_length)
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    predictions = []
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            preds = model(x_batch)
            predictions.append(preds.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return np.concatenate(predictions)
