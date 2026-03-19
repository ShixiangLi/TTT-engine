"""
CMAPSS数据加载器。

功能：
- 加载原始CMAPSS文本文件
- Min-Max归一化（基于训练集统计量）
- 滑动窗口生成
- 分段线性RUL目标值计算
- 退化趋势标签生成（辅助任务）
- 域内相位划分（早期/中期 vs 晚期退化）
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

from src.config import Config


# ──────────────── Column Definitions ────────────────

COLUMN_NAMES = (
    ['engine_id', 'cycle'] +
    [f'op_setting_{i}' for i in range(1, 4)] +
    [f'sensor_{i}' for i in range(1, 22)]
)

SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]
OP_COLS = [f'op_setting_{i}' for i in range(1, 4)]


# ──────────────── Raw Data Loading ────────────────

def load_raw_data(data_dir: str, subset: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Load raw CMAPSS data for a given subset (FD001, FD002, etc.).
    
    Returns:
        train_df: Training dataframe
        test_df: Test dataframe
        rul_targets: True RUL values for test engines (one per engine)
    """
    train_path = os.path.join(data_dir, f'train_{subset}.txt')
    test_path = os.path.join(data_dir, f'test_{subset}.txt')
    rul_path = os.path.join(data_dir, f'RUL_{subset}.txt')

    train_df = pd.read_csv(train_path, sep=r'\s+', header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, sep=r'\s+', header=None, names=COLUMN_NAMES)
    rul_targets = pd.read_csv(rul_path, sep=r'\s+', header=None).values.flatten()

    return train_df, test_df, rul_targets


# ──────────────── RUL Computation ────────────────

def compute_rul(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """
    Compute RUL for each row in a training dataframe.
    Uses piecewise-linear: RUL is capped at max_rul.
    """
    df = df.copy()
    max_cycles = df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']
    df = df.merge(max_cycles, on='engine_id')
    df['rul'] = df['max_cycle'] - df['cycle']
    df['rul'] = df['rul'].clip(upper=max_rul)
    df.drop('max_cycle', axis=1, inplace=True)
    return df


def compute_test_rul(test_df: pd.DataFrame, rul_targets: np.ndarray, max_rul: int = 125) -> pd.DataFrame:
    """
    Compute RUL for each row in the test dataframe.
    rul_targets gives the RUL at the last cycle of each test engine.
    """
    test_df = test_df.copy()
    max_cycles = test_df.groupby('engine_id')['cycle'].max().reset_index()
    max_cycles.columns = ['engine_id', 'max_cycle']

    # Create a mapping from engine_id to its true RUL at cutoff
    engine_ids = sorted(test_df['engine_id'].unique())
    rul_map = dict(zip(engine_ids, rul_targets))

    test_df = test_df.merge(max_cycles, on='engine_id')
    test_df['rul'] = test_df.apply(
        lambda row: (row['max_cycle'] - row['cycle']) + rul_map[row['engine_id']],
        axis=1
    )
    test_df['rul'] = test_df['rul'].clip(upper=max_rul)
    test_df.drop('max_cycle', axis=1, inplace=True)
    return test_df


# ──────────────── Degradation Trend Labels ────────────────

def compute_degradation_trend(df: pd.DataFrame, window: int = 10) -> np.ndarray:
    """
    Compute degradation trend labels for the auxiliary task.
    For each time step, compute the local gradient of a simple health index
    (mean of normalized sensor values) over a local window.
    
    Labels:
        0 = decelerating (degradation slowing down, gradient becoming less negative)
        1 = stable (gradient near zero)
        2 = accelerating (degradation speeding up, gradient becoming more negative)
    
    Returns:
        Array of trend labels, same length as df
    """
    trends = np.ones(len(df), dtype=np.int64)  # Default: stable

    for engine_id in df['engine_id'].unique():
        mask = df['engine_id'] == engine_id
        engine_data = df.loc[mask]
        indices = engine_data.index.values

        # Use RUL rate of change as proxy for degradation trend
        rul_values = engine_data['rul'].values.astype(float)
        n = len(rul_values)

        for i in range(n):
            start = max(0, i - window)
            end = min(n, i + window + 1)
            local_rul = rul_values[start:end]

            if len(local_rul) < 3:
                trends[indices[i]] = 1  # stable
                continue

            # Compute second derivative (acceleration of degradation)
            # First differences
            diffs = np.diff(local_rul)
            if len(diffs) < 2:
                trends[indices[i]] = 1
                continue

            # Second differences (acceleration)
            second_diffs = np.diff(diffs)
            avg_accel = np.mean(second_diffs)

            # Thresholds for classification
            if avg_accel < -0.1:
                trends[indices[i]] = 2  # accelerating degradation
            elif avg_accel > 0.1:
                trends[indices[i]] = 0  # decelerating degradation
            else:
                trends[indices[i]] = 1  # stable

    return trends


# ──────────────── Feature Selection & Normalization ────────────────

def select_features(df: pd.DataFrame, config: Config) -> np.ndarray:
    """Select informative sensor columns."""
    sensor_indices = config.data.selected_sensors
    selected_cols = [f'sensor_{i}' for i in sensor_indices]
    # Filter to existing columns only
    existing = [c for c in selected_cols if c in df.columns]
    return df[existing].values


def fit_scaler(train_features: np.ndarray) -> MinMaxScaler:
    """Fit a MinMaxScaler on training features."""
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(train_features)
    return scaler


# ──────────────── Sliding Window Dataset ────────────────

class CMAPSSDataset(Dataset):
    """
    PyTorch Dataset for CMAPSS with sliding windows.
    
    Each sample is a (window, rul_target, trend_label) tuple.
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        trend_labels: np.ndarray,
        engine_ids: np.ndarray,
        window_size: int = 30,
        engine_list: Optional[List[int]] = None
    ):
        """
        Args:
            features: Normalized sensor features [N, D]
            targets: RUL targets [N]
            trend_labels: Degradation trend labels [N]
            engine_ids: Engine ID for each row [N]
            window_size: Sliding window size
            engine_list: If provided, only use these engine IDs
        """
        self.window_size = window_size
        self.samples = []
        self.rul_targets = []
        self.trend_targets = []

        unique_engines = engine_list if engine_list is not None else np.unique(engine_ids)

        for eid in unique_engines:
            mask = engine_ids == eid
            eng_features = features[mask]
            eng_targets = targets[mask]
            eng_trends = trend_labels[mask]
            n = len(eng_features)

            for i in range(n):
                if i + 1 < window_size:
                    # Pad with first row repeated
                    pad_len = window_size - (i + 1)
                    window = np.vstack([
                        np.tile(eng_features[0], (pad_len, 1)),
                        eng_features[:i + 1]
                    ])
                else:
                    window = eng_features[i + 1 - window_size:i + 1]

                self.samples.append(window)
                self.rul_targets.append(eng_targets[i])
                self.trend_targets.append(eng_trends[i])

        self.samples = np.array(self.samples, dtype=np.float32)
        self.rul_targets = np.array(self.rul_targets, dtype=np.float32)
        self.trend_targets = np.array(self.trend_targets, dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.samples[idx]),
            torch.FloatTensor([self.rul_targets[idx]]),
            torch.LongTensor([self.trend_targets[idx]])
        )


class CMAPSSTestDataset(Dataset):
    """
    Test dataset: returns the LAST window of each engine 
    (for final RUL prediction) plus the full engine sequence for TTT.
    """

    def __init__(
        self,
        features: np.ndarray,
        engine_ids: np.ndarray,
        window_size: int = 30,
        targets: Optional[np.ndarray] = None,
        trend_labels: Optional[np.ndarray] = None
    ):
        self.window_size = window_size
        self.windows = []         # Last window for prediction
        self.full_sequences = []  # Full engine sequence for TTT
        self.rul_targets = []     # True RUL at cutoff for each engine
        self.seq_targets = []     # Full RUL sequence per engine
        self.seq_trends = []      # Full trend sequence per engine

        unique_engines = sorted(np.unique(engine_ids))

        for eid in unique_engines:
            mask = engine_ids == eid
            eng_features = features[mask]
            n = len(eng_features)

            # Last window for prediction
            if n >= window_size:
                last_window = eng_features[-window_size:]
            else:
                pad_len = window_size - n
                last_window = np.vstack([
                    np.tile(eng_features[0], (pad_len, 1)),
                    eng_features
                ])
            self.windows.append(last_window)

            # Full sequence (all windows for TTT)
            all_windows = []
            for i in range(n):
                if i + 1 < window_size:
                    pad_len = window_size - (i + 1)
                    window = np.vstack([
                        np.tile(eng_features[0], (pad_len, 1)),
                        eng_features[:i + 1]
                    ])
                else:
                    window = eng_features[i + 1 - window_size:i + 1]
                all_windows.append(window)
            self.full_sequences.append(np.array(all_windows, dtype=np.float32))

            if targets is not None:
                eng_targets = targets[mask]
                self.rul_targets.append(eng_targets[-1])  # RUL at cutoff
                self.seq_targets.append(eng_targets)
            if trend_labels is not None:
                eng_trends = trend_labels[mask]
                self.seq_trends.append(eng_trends)

        self.windows = np.array(self.windows, dtype=np.float32)
        if targets is not None:
            self.rul_targets = np.array(self.rul_targets, dtype=np.float32)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return {
            'window': torch.FloatTensor(self.windows[idx]),
            'full_sequence': torch.FloatTensor(self.full_sequences[idx]),
            'rul_target': torch.FloatTensor([self.rul_targets[idx]]) if len(self.rul_targets) > 0 else None,
            'seq_targets': torch.FloatTensor(self.seq_targets[idx]) if len(self.seq_targets) > 0 else None,
            'seq_trends': torch.LongTensor(self.seq_trends[idx]) if len(self.seq_trends) > 0 else None,
        }


# ──────────────── Data Preparation Functions ────────────────

def prepare_full_train_data(config: Config, subset: str = 'FD001'):
    """
    Prepare full training data with train/val split.
    
    Returns:
        train_dataset, val_dataset, scaler, test_dataset
    """
    train_df, test_df, rul_targets = load_raw_data(config.data.data_dir, subset)

    # Compute RUL
    train_df = compute_rul(train_df, config.data.max_rul)
    test_df = compute_test_rul(test_df, rul_targets, config.data.max_rul)

    # Extract features
    train_features = select_features(train_df, config)
    test_features = select_features(test_df, config)

    # Fit scaler on training data
    scaler = fit_scaler(train_features)
    train_features_norm = scaler.transform(train_features)
    test_features_norm = scaler.transform(test_features)

    # Compute degradation trends
    train_trends = compute_degradation_trend(train_df)
    test_trends = compute_degradation_trend(test_df)

    # Train/val split by engine ID
    engine_ids = train_df['engine_id'].values
    unique_engines = np.unique(engine_ids)
    np.random.shuffle(unique_engines)
    split_idx = int(len(unique_engines) * config.data.train_ratio)
    train_engines = unique_engines[:split_idx]
    val_engines = unique_engines[split_idx:]

    train_dataset = CMAPSSDataset(
        train_features_norm, train_df['rul'].values, train_trends,
        engine_ids, config.data.window_size, list(train_engines)
    )
    val_dataset = CMAPSSDataset(
        train_features_norm, train_df['rul'].values, train_trends,
        engine_ids, config.data.window_size, list(val_engines)
    )

    test_engine_ids = test_df['engine_id'].values
    test_dataset = CMAPSSTestDataset(
        test_features_norm, test_engine_ids, config.data.window_size,
        targets=test_df['rul'].values, trend_labels=test_trends
    )

    print(f"  [{subset}] Train samples: {len(train_dataset)}, "
          f"Val samples: {len(val_dataset)}, "
          f"Test engines: {len(test_dataset)}")

    return train_dataset, val_dataset, scaler, test_dataset, rul_targets


def prepare_intra_domain_data(config: Config, subset: str = 'FD001'):
    """
    Prepare data for intra-domain experiment.
    Training uses only the first `train_fraction` of each engine's lifecycle.
    Testing uses the full test set.
    
    Returns:
        train_dataset, val_dataset, scaler, test_dataset, rul_targets
    """
    train_df, test_df, rul_targets = load_raw_data(config.data.data_dir, subset)

    # Compute RUL
    train_df = compute_rul(train_df, config.data.max_rul)
    test_df = compute_test_rul(test_df, rul_targets, config.data.max_rul)

    # Truncate training data to early-to-mid degradation
    frac = config.data.intra_domain_train_fraction
    truncated_dfs = []
    for eid in train_df['engine_id'].unique():
        eng = train_df[train_df['engine_id'] == eid]
        n_keep = max(1, int(len(eng) * frac))
        truncated_dfs.append(eng.iloc[:n_keep])
    train_df_trunc = pd.concat(truncated_dfs, ignore_index=True)

    # Extract and normalize features (use truncated training data for scaler)
    train_features = select_features(train_df_trunc, config)
    test_features = select_features(test_df, config)

    scaler = fit_scaler(train_features)
    train_features_norm = scaler.transform(train_features)
    test_features_norm = scaler.transform(test_features)

    # Compute degradation trends
    train_trends = compute_degradation_trend(train_df_trunc)
    test_trends = compute_degradation_trend(test_df)

    # Train/val split
    engine_ids = train_df_trunc['engine_id'].values
    unique_engines = np.unique(engine_ids)
    np.random.shuffle(unique_engines)
    split_idx = int(len(unique_engines) * config.data.train_ratio)
    train_engines = unique_engines[:split_idx]
    val_engines = unique_engines[split_idx:]

    train_dataset = CMAPSSDataset(
        train_features_norm, train_df_trunc['rul'].values, train_trends,
        engine_ids, config.data.window_size, list(train_engines)
    )
    val_dataset = CMAPSSDataset(
        train_features_norm, train_df_trunc['rul'].values, train_trends,
        engine_ids, config.data.window_size, list(val_engines)
    )

    test_engine_ids = test_df['engine_id'].values
    test_dataset = CMAPSSTestDataset(
        test_features_norm, test_engine_ids, config.data.window_size,
        targets=test_df['rul'].values, trend_labels=test_trends
    )

    print(f"  [{subset} Intra-Domain] Train (first {frac*100:.0f}%): {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Test engines: {len(test_dataset)}")

    return train_dataset, val_dataset, scaler, test_dataset, rul_targets


def prepare_inter_domain_data(config: Config, source: str = 'FD001', target: str = 'FD002'):
    """
    Prepare data for inter-domain experiment.
    Train on source domain, test on target domain.
    
    Returns:
        train_dataset, val_dataset, scaler, target_test_dataset, target_rul_targets
    """
    # Source domain (training)
    source_train_df, _, _ = load_raw_data(config.data.data_dir, source)
    source_train_df = compute_rul(source_train_df, config.data.max_rul)

    # Target domain (testing)
    _, target_test_df, target_rul_targets = load_raw_data(config.data.data_dir, target)
    target_test_df = compute_test_rul(target_test_df, target_rul_targets, config.data.max_rul)

    # Features & normalization (fit on source)
    source_features = select_features(source_train_df, config)
    target_features = select_features(target_test_df, config)

    scaler = fit_scaler(source_features)
    source_features_norm = scaler.transform(source_features)
    target_features_norm = scaler.transform(target_features)

    # Compute degradation trends
    source_trends = compute_degradation_trend(source_train_df)
    target_trends = compute_degradation_trend(target_test_df)

    # Train/val split on source
    engine_ids = source_train_df['engine_id'].values
    unique_engines = np.unique(engine_ids)
    np.random.shuffle(unique_engines)
    split_idx = int(len(unique_engines) * config.data.train_ratio)
    train_engines = unique_engines[:split_idx]
    val_engines = unique_engines[split_idx:]

    train_dataset = CMAPSSDataset(
        source_features_norm, source_train_df['rul'].values, source_trends,
        engine_ids, config.data.window_size, list(train_engines)
    )
    val_dataset = CMAPSSDataset(
        source_features_norm, source_train_df['rul'].values, source_trends,
        engine_ids, config.data.window_size, list(val_engines)
    )

    target_engine_ids = target_test_df['engine_id'].values
    target_test_dataset = CMAPSSTestDataset(
        target_features_norm, target_engine_ids, config.data.window_size,
        targets=target_test_df['rul'].values, trend_labels=target_trends
    )

    print(f"  [Inter-Domain {source}->{target}] Train: {len(train_dataset)}, "
          f"Val: {len(val_dataset)}, Target test engines: {len(target_test_dataset)}")

    return train_dataset, val_dataset, scaler, target_test_dataset, target_rul_targets


def create_dataloader(dataset: Dataset, batch_size: int, shuffle: bool = True,
                      num_workers: int = 4) -> DataLoader:
    """Create a DataLoader from a dataset."""
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True, drop_last=False
    )
