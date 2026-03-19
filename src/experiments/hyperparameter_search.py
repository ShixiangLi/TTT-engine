"""
TTT超参数网格搜索。

搜索维度：
- TTT步数: [1, 3, 5, 10, 15, 20]
- TTT学习率: [1e-5, 5e-5, 1e-4, 5e-4]
- 适应层数: [1, 2, 3]
- 掩码比例: [0.2, 0.3, 0.4, 0.5]
"""

import os
import json
import itertools
from typing import Dict, List

import numpy as np
import torch

from src.config import Config
from src.models.ttt_model import TTTModel
from src.utils import compute_rmse, compute_score, get_device


def evaluate_ttt_config(
    ttt_model: TTTModel,
    test_dataset,
    device,
    ttt_steps: int,
    ttt_lr: float,
    adapt_layers: int,
    mask_ratio: float,
):
    """Evaluate a specific TTT configuration."""
    # Temporarily override TTT parameters
    orig_steps = ttt_model.ttt_steps
    orig_lr = ttt_model.ttt_lr
    orig_layers = ttt_model.adapt_last_n_layers
    orig_mask = ttt_model.mask_ratio

    ttt_model.ttt_steps = ttt_steps
    ttt_model.ttt_lr = ttt_lr
    ttt_model.adapt_last_n_layers = adapt_layers
    ttt_model.mask_ratio = mask_ratio

    predictions, targets = [], []

    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        window = sample['window'].unsqueeze(0).to(device)
        full_seq = sample['full_sequence'].to(device)
        target = sample['rul_target']

        _, pred = ttt_model.predict_with_ttt(window, full_seq)

        predictions.append(pred.cpu().item())
        targets.append(target.item() if torch.is_tensor(target) else target)

    preds = np.array(predictions)
    tgts = np.array(targets)

    # Restore original parameters
    ttt_model.ttt_steps = orig_steps
    ttt_model.ttt_lr = orig_lr
    ttt_model.adapt_last_n_layers = orig_layers
    ttt_model.mask_ratio = orig_mask

    return {
        'rmse': float(compute_rmse(preds, tgts)),
        'score': float(compute_score(preds, tgts)),
    }


def run_hyperparameter_search(
    ttt_model: TTTModel,
    test_dataset,
    config: Config,
    scenario_name: str = "hp_search",
    quick: bool = False,
):
    """
    Grid search over TTT hyperparameters.
    """
    device = get_device(config.device)
    save_dir = os.path.join(config.results_dir, scenario_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Hyperparameter Search: {scenario_name}")
    print(f"{'='*60}")

    if quick:
        steps_grid = [3, 10, 20]
        lr_grid = [5e-5, 1e-4]
        layers_grid = [1, 2]
        mask_grid = [0.3, 0.4]
    else:
        steps_grid = [1, 3, 5, 10, 15, 20]
        lr_grid = [1e-5, 5e-5, 1e-4, 5e-4]
        layers_grid = [1, 2, 3]
        mask_grid = [0.2, 0.3, 0.4, 0.5]

    # Evaluate No TTT baseline
    ttt_model.model.eval()
    no_ttt_preds, no_ttt_tgts = [], []
    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        window = sample['window'].unsqueeze(0).to(device)
        target = sample['rul_target']
        pred = ttt_model.predict(window)
        no_ttt_preds.append(pred.cpu().item())
        no_ttt_tgts.append(target.item() if torch.is_tensor(target) else target)
    baseline_rmse = float(compute_rmse(np.array(no_ttt_preds), np.array(no_ttt_tgts)))
    print(f"\n  Baseline (No TTT): RMSE = {baseline_rmse:.4f}")

    all_results = {'baseline_rmse': baseline_rmse, 'configs': []}

    # ───── Search 1: Steps × LR (fixed layers=2, mask=0.4) ─────
    print(f"\n  [Search 1] Steps × LR (layers=2, mask=0.4)")
    print(f"  Grid: steps={steps_grid}, lr={lr_grid}")

    for steps in steps_grid:
        row = []
        for lr in lr_grid:
            result = evaluate_ttt_config(
                ttt_model, test_dataset, device,
                ttt_steps=steps, ttt_lr=lr,
                adapt_layers=2, mask_ratio=0.4,
            )
            imp = (baseline_rmse - result['rmse']) / baseline_rmse * 100
            row.append(f"{result['rmse']:.2f} ({imp:+.1f}%)")
            all_results['configs'].append({
                'steps': steps, 'lr': lr,
                'layers': 2, 'mask': 0.4, **result,
            })
        print(f"    steps={steps:2d}: {' | '.join(row)}")

    # ───── Search 2: Layers × Mask (fixed steps=10, lr=1e-4) ─────
    print(f"\n  [Search 2] Layers × Mask (steps=10, lr=1e-4)")

    for layers in layers_grid:
        row = []
        for mask in mask_grid:
            result = evaluate_ttt_config(
                ttt_model, test_dataset, device,
                ttt_steps=10, ttt_lr=1e-4,
                adapt_layers=layers, mask_ratio=mask,
            )
            imp = (baseline_rmse - result['rmse']) / baseline_rmse * 100
            row.append(f"{result['rmse']:.2f} ({imp:+.1f}%)")
            all_results['configs'].append({
                'steps': 10, 'lr': 1e-4,
                'layers': layers, 'mask': mask, **result,
            })
        print(f"    layers={layers}: {' | '.join(row)}")

    # Save results
    results_path = os.path.join(save_dir, 'hp_search_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Find best config
    best = min(all_results['configs'], key=lambda x: x['rmse'])
    imp = (baseline_rmse - best['rmse']) / baseline_rmse * 100
    print(f"\n  Best TTT Config: RMSE={best['rmse']:.4f} ({imp:+.1f}%) "
          f"(steps={best['steps']}, lr={best['lr']}, "
          f"layers={best['layers']}, mask={best['mask']})")

    # Generate heatmap
    _plot_hp_heatmap(all_results, steps_grid, lr_grid, baseline_rmse, save_dir)

    return all_results


def _plot_hp_heatmap(results, steps_grid, lr_grid, baseline_rmse, save_dir):
    """Generate heatmap of RMSE improvement for Steps × LR."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    configs = [c for c in results['configs']
               if c['layers'] == 2 and c['mask'] == 0.4]

    rmse_matrix = np.full((len(steps_grid), len(lr_grid)), np.nan)
    for c in configs:
        if c['steps'] in steps_grid and c['lr'] in lr_grid:
            i = steps_grid.index(c['steps'])
            j = lr_grid.index(c['lr'])
            rmse_matrix[i, j] = (baseline_rmse - c['rmse']) / baseline_rmse * 100

    im = ax.imshow(rmse_matrix, cmap='RdYlGn', aspect='auto')
    ax.set_xticks(range(len(lr_grid)))
    ax.set_xticklabels([f'{lr:.0e}' for lr in lr_grid])
    ax.set_yticks(range(len(steps_grid)))
    ax.set_yticklabels(steps_grid)
    ax.set_xlabel('TTT Learning Rate')
    ax.set_ylabel('TTT Steps')
    ax.set_title('Vanilla TTT: RMSE Improvement %')

    for i in range(len(steps_grid)):
        for j in range(len(lr_grid)):
            if not np.isnan(rmse_matrix[i, j]):
                ax.text(j, i, f'{rmse_matrix[i,j]:+.1f}%',
                        ha='center', va='center', fontsize=8,
                        color='black' if abs(rmse_matrix[i,j]) < 2 else 'white')

    plt.colorbar(im, ax=ax, label='RMSE Improvement %')

    plt.tight_layout()
    path = os.path.join(save_dir, 'hp_search_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Plot saved] {path}")
