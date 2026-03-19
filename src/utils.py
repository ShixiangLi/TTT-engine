"""
工具函数：评估指标、可视化、随机种子等。
"""

import os
import random
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_str: str) -> torch.device:
    """Get torch device, fallback to CPU if CUDA unavailable."""
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ──────────────────────────── Metrics ────────────────────────────

def compute_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def compute_score(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Compute CMAPSS asymmetric scoring function.
    s_i = exp(-d_i / 13) - 1  if d_i < 0 (early prediction)
    s_i = exp(d_i / 10) - 1   if d_i >= 0 (late prediction)
    """
    diff = predictions - targets  # positive = late, negative = early
    scores = np.where(
        diff < 0,
        np.exp(-diff / 13.0) - 1,
        np.exp(diff / 10.0) - 1
    )
    return float(np.sum(scores))


# ──────────────────────────── Plotting ────────────────────────────

def plot_rul_predictions(
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    save_path: str,
    title: str = "RUL Predictions"
):
    """
    Plot RUL predictions vs ground truth for multiple methods.
    
    Args:
        predictions: Dict mapping method name to prediction array
        targets: Ground truth RUL values
        save_path: Path to save the figure
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    engine_ids = np.arange(len(targets))

    ax.bar(engine_ids, targets, alpha=0.3, color='gray', label='True RUL', width=0.8)

    colors = ['#e74c3c', '#3498db', '#2ecc71']
    markers = ['x', 's', 'D']
    for (name, preds), color, marker in zip(predictions.items(), colors, markers):
        ax.scatter(engine_ids, preds, color=color, marker=marker, s=30,
                   label=f'{name} (RMSE={compute_rmse(preds, targets):.2f})',
                   zorder=3, alpha=0.8)

    ax.set_xlabel('Engine Index', fontsize=12)
    ax.set_ylabel('RUL', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot saved] {save_path}")


def plot_error_distribution(
    predictions: Dict[str, np.ndarray],
    targets: np.ndarray,
    save_path: str,
    title: str = "Error Distribution"
):
    """Plot error distribution histograms for multiple methods."""
    n_methods = len(predictions)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5), squeeze=False)

    colors = ['#e74c3c', '#3498db', '#2ecc71']
    for idx, ((name, preds), color) in enumerate(zip(predictions.items(), colors)):
        errors = preds - targets
        ax = axes[0, idx]
        ax.hist(errors, bins=30, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Prediction Error', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title(f'{name}\nMean={np.mean(errors):.2f}, Std={np.std(errors):.2f}', fontsize=12)
        ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot saved] {save_path}")


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_rmses: List[float],
    save_path: str
):
    """Plot training and validation loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=1.5)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=1.5)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_rmses, 'g-', linewidth=1.5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('RMSE', fontsize=12)
    ax2.set_title('Validation RMSE', fontsize=14)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot saved] {save_path}")


def plot_adaptation_effect(
    before_preds: np.ndarray,
    after_preds: np.ndarray,
    targets: np.ndarray,
    save_path: str,
    title: str = "TTT Adaptation Effect"
):
    """Visualize how TTT adaptation changes predictions."""
    fig, ax = plt.subplots(figsize=(14, 6))
    engine_ids = np.arange(len(targets))

    ax.bar(engine_ids, targets, alpha=0.2, color='gray', label='True RUL', width=0.8)
    ax.scatter(engine_ids, before_preds, color='#e74c3c', marker='x', s=25,
               label=f'Before TTT (RMSE={compute_rmse(before_preds, targets):.2f})',
               alpha=0.7, zorder=3)
    ax.scatter(engine_ids, after_preds, color='#2ecc71', marker='D', s=25,
               label=f'After TTT (RMSE={compute_rmse(after_preds, targets):.2f})',
               alpha=0.7, zorder=3)

    # Draw arrows showing adaptation direction for a subset
    step = max(1, len(engine_ids) // 30)
    for i in range(0, len(engine_ids), step):
        ax.annotate('', xy=(i, after_preds[i]), xytext=(i, before_preds[i]),
                     arrowprops=dict(arrowstyle='->', color='#9b59b6', alpha=0.5, lw=1))

    ax.set_xlabel('Engine Index', fontsize=12)
    ax.set_ylabel('RUL', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot saved] {save_path}")


# ──────────────────────────── I/O ────────────────────────────

def save_results(results: Dict, save_path: str):
    """Save results dict to JSON."""
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    with open(save_path, 'w') as f:
        json.dump(convert(results), f, indent=2)
    print(f"  [Results saved] {save_path}")


def load_results(load_path: str) -> Dict:
    """Load results dict from JSON."""
    with open(load_path, 'r') as f:
        return json.load(f)
