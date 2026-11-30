import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler

def load_and_clean_df(file_path: str, target_col: str) -> pd.DataFrame:
    df = pd.read_excel(file_path) if file_path.endswith(".xlsx") else pd.read_csv(file_path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    feature_cols = [c for c in df.columns if c != target_col]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df

class IDSSequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray | None, window_size: int = 5, stride: int = 1, label_strategy: str = "last"):
        self.window_size = window_size
        self.stride = stride
        self.label_strategy = label_strategy
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long) if labels is not None else None
        self.indices = list(range(0, len(self.X) - window_size + 1, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        start = self.indices[idx]
        end = start + self.window_size
        seq_x = self.X[start:end].reshape(-1)
        if self.y is None:
            return seq_x
        window_y = self.y[start:end]
        target = window_y[-1] if self.label_strategy == "last" else torch.mode(window_y).values
        return seq_x, target

def prepare_datasets(df: pd.DataFrame, target_col: str, class_names: list[str], window_size: int, stride: int, test_size: float):
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    df = df[df[target_col].isin(class_to_idx)].copy()
    feature_cols = [c for c in df.columns if c != target_col]
    X_raw = df[feature_cols].values.astype(np.float32)
    y_raw = df[target_col].map(class_to_idx).values.astype(np.int64)
    split_idx = int(len(X_raw) * (1.0 - test_size))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_raw[:split_idx])
    X_val = scaler.transform(X_raw[split_idx:])
    train_ds = IDSSequenceDataset(X_train, y_raw[:split_idx], window_size=window_size, stride=stride)
    val_ds = IDSSequenceDataset(X_val, y_raw[split_idx:], window_size=window_size, stride=stride)
    return train_ds, val_ds, scaler, feature_cols
