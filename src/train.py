"""
训练流水线。

支持：
- RUL预测损失 (MSE) + 退化趋势辅助损失 (CrossEntropy)
- 余弦退火学习率
- 基于验证集RMSE的早停
- 模型检查点保存
"""

import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import Config
from src.models.transformer_backbone import RULTransformerModel
from src.models.ttt_model import TTTModel
from src.utils import compute_rmse, plot_training_curves


def train_one_epoch(ttt_model, dataloader, optimizer, device, config):
    """单个epoch训练"""
    ttt_model.model.train()
    epoch_losses = {'total': 0.0, 'rul': 0.0, 'trend': 0.0}
    n_batches = 0

    for batch in dataloader:
        windows, rul_targets, trend_targets = batch
        windows = windows.to(device)
        rul_targets = rul_targets.to(device)
        trend_targets = trend_targets.to(device).squeeze(-1)

        rul_pred, trend_logits, _ = ttt_model.training_forward(windows)
        total_loss, losses = ttt_model.compute_training_loss(
            rul_pred, rul_targets, trend_logits, trend_targets
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ttt_model.parameters(), config.train.grad_clip)
        optimizer.step()

        for k, v in losses.items():
            epoch_losses[k] += v
        n_batches += 1

    for k in epoch_losses:
        epoch_losses[k] /= max(n_batches, 1)
    return epoch_losses


@torch.no_grad()
def validate(ttt_model, dataloader, device, config):
    """验证集评估"""
    ttt_model.model.eval()
    epoch_losses = {'total': 0.0, 'rul': 0.0, 'trend': 0.0}
    all_preds, all_targets = [], []
    n_batches = 0

    for batch in dataloader:
        windows, rul_targets, trend_targets = batch
        windows = windows.to(device)
        rul_targets = rul_targets.to(device)
        trend_targets = trend_targets.to(device).squeeze(-1)

        rul_pred, trend_logits, _ = ttt_model.training_forward(windows)
        _, losses = ttt_model.compute_training_loss(
            rul_pred, rul_targets, trend_logits, trend_targets
        )

        all_preds.append(rul_pred.cpu().numpy())
        all_targets.append(rul_targets.cpu().numpy())
        for k, v in losses.items():
            epoch_losses[k] += v
        n_batches += 1

    for k in epoch_losses:
        epoch_losses[k] /= max(n_batches, 1)

    preds = np.concatenate(all_preds).flatten()
    targets = np.concatenate(all_targets).flatten()
    return epoch_losses, compute_rmse(preds, targets)


def train_model(config: Config, train_loader, val_loader, scenario_name="default"):
    """完整训练流水线，返回训练好的TTT模型。"""
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Training: {scenario_name}")
    print(f"  Device: {device}")
    print(f"{'='*60}")

    model = RULTransformerModel(
        n_features=config.model.n_features,
        d_model=config.model.d_model,
        n_heads=config.model.n_heads,
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        dropout=config.model.dropout,
        n_trend_classes=config.model.n_trend_classes
    ).to(device)

    ttt_model = TTTModel(
        model=model,
        ttt_lr=config.ttt.ttt_lr,
        ttt_steps=config.ttt.ttt_steps,
        mask_ratio=config.ttt.mask_ratio,
        lambda_aux=config.train.lambda_aux,
        adapt_last_n_layers=config.ttt.adapt_last_n_layers,
    ).to(device)

    total_params = sum(p.numel() for p in ttt_model.parameters())
    print(f"  Total params: {total_params:,}")

    optimizer = optim.AdamW(
        ttt_model.parameters(), lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.train.epochs, eta_min=1e-6
    )

    best_val_rmse = float('inf')
    patience_counter = 0
    train_hist, val_hist, rmse_hist = [], [], []
    ckpt_path = os.path.join(config.checkpoint_dir, f'{scenario_name}_best.pth')

    start = time.time()
    for epoch in range(1, config.train.epochs + 1):
        train_losses = train_one_epoch(ttt_model, train_loader, optimizer, device, config)
        val_losses, val_rmse = validate(ttt_model, val_loader, device, config)
        scheduler.step()

        train_hist.append(train_losses['total'])
        val_hist.append(val_losses['total'])
        rmse_hist.append(val_rmse)

        if epoch % 5 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch:3d}/{config.train.epochs} | "
                  f"Train Loss: {train_losses['total']:.4f} | "
                  f"Val Loss: {val_losses['total']:.4f} | "
                  f"Val RMSE: {val_rmse:.4f} | LR: {lr:.6f}")

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            patience_counter = 0
            torch.save({
                'epoch': epoch, 'model_state_dict': ttt_model.state_dict(),
                'val_rmse': val_rmse,
            }, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= config.train.patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(best val RMSE: {best_val_rmse:.4f})")
                break

    elapsed = time.time() - start
    print(f"\n  Training completed in {elapsed/60:.1f} minutes")
    print(f"  Best validation RMSE: {best_val_rmse:.4f}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ttt_model.load_state_dict(ckpt['model_state_dict'])

    plot_path = os.path.join(config.results_dir, f'{scenario_name}_training_curves.png')
    plot_training_curves(train_hist, val_hist, rmse_hist, plot_path)

    return ttt_model
