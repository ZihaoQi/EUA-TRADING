import pandas as pd
import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime

def create_sequences(df, feature_cols, target_col, seq_len):
    """Create sequences for time series prediction with date tracking."""
    feature_scaler = MinMaxScaler()
    df_features_scaled = pd.DataFrame(
        feature_scaler.fit_transform(df[feature_cols]),
        columns=feature_cols,
        index=df.index
    )
    target = df[target_col].values
    trading_indices = np.where(~np.isnan(target))[0]

    X, y, dates = [], [], []
    for i in trading_indices:
        if i >= seq_len:
            X.append(df_features_scaled.iloc[i - seq_len:i].values)
            y.append(target[i])
            dates.append(df.index[i])

    X = np.array(X)
    y = np.array(y)
    dates = np.array(dates)

    target_scaler = MinMaxScaler()
    y_scaled = target_scaler.fit_transform(y.reshape(-1, 1))

    print(f"Created {len(X)} sequences of length {seq_len}")
    print(f"Date range: {dates[0]} to {dates[-1]}")
    return X, y_scaled, dates, feature_scaler, target_scaler


class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])


def train_model(model, train_loader, test_loader, device, config):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    history = {'train_loss': [], 'test_loss': []}

    print(f"\n{'='*60}")
    print(f"{'='*60}\n")

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        avg_train_loss = train_loss / len(train_loader)

        # Evaluation
        model.eval()
        test_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                output = model(X_batch)
                test_loss += criterion(output, y_batch).item()
        avg_test_loss = test_loss / len(test_loader)

        history['train_loss'].append(avg_train_loss)
        history['test_loss'].append(avg_test_loss)

        print(f'Epoch {epoch+1:3d}/{config["epochs"]} | Train: {avg_train_loss:.6f} | Test: {avg_test_loss:.6f}')

    return model, history

def evaluate_and_plot(model, X_test, y_test, dates_test, target_scaler, model_name, device):
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_pred = model(X_test_tensor).cpu().numpy()
        y_pred_inv = target_scaler.inverse_transform(y_pred)
        y_test_inv = target_scaler.inverse_transform(y_test)

    # Plot
    plt.figure(figsize=(14, 7))
    plt.plot(dates_test, y_test_inv, label='True Values', linewidth=2, alpha=0.8)
    plt.plot(dates_test, y_pred_inv, label='Predicted Values', linewidth=2, alpha=0.8)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45, ha='right')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('EUA price (€/t)', fontsize=12)
    plt.title(f'{model_name} - Predictions vs True Values', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Metrics
    mse = np.mean((y_pred_inv - y_test_inv) ** 2)
    mae = np.mean(np.abs(y_pred_inv - y_test_inv))
    rmse = np.sqrt(mse)
    print(f'{model_name} Performance:')
    print(f' RMSE: {rmse:.4f}')
    print(f' MAE: {mae:.4f}')
    print(f' MSE: {mse:.4f}\n')
    return y_pred_inv

def plot_training_history(history, model_name):
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Training Loss', linewidth=2)
    plt.plot(history['test_loss'], label='Test Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{model_name} - Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()