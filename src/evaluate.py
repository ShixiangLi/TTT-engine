"""
评估流水线：对比 No-TTT 与 Vanilla TTT 的性能。
"""

import os
import json
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.config import Config
from src.models.ttt_model import TTTModel
from src.utils import (
    compute_rmse, compute_score, get_device,
    plot_rul_predictions, plot_error_distribution,
    plot_adaptation_effect, save_results
)


def evaluate_no_ttt(ttt_model: TTTModel, test_dataset, device) -> Tuple[Dict, np.ndarray]:
    """无TTT评估（标准推理）"""
    ttt_model.model.eval()
    predictions = []
    targets = []

    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        window = sample['window'].unsqueeze(0).to(device)
        target = sample['rul_target']

        pred = ttt_model.predict(window)
        predictions.append(pred.cpu().item())
        targets.append(target.item() if torch.is_tensor(target) else target)

    preds = np.array(predictions)
    tgts = np.array(targets)
    return {'rmse': compute_rmse(preds, tgts), 'score': compute_score(preds, tgts)}, preds


def evaluate_ttt(ttt_model: TTTModel, test_dataset, device) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Vanilla TTT评估"""
    predictions_before, predictions_after, targets = [], [], []

    for i in tqdm(range(len(test_dataset)), desc="    Vanilla TTT", leave=False):
        sample = test_dataset[i]
        window = sample['window'].unsqueeze(0).to(device)
        full_seq = sample['full_sequence'].to(device)
        target = sample['rul_target']

        before, after = ttt_model.predict_with_ttt(window, full_seq)

        predictions_before.append(before.cpu().item())
        predictions_after.append(after.cpu().item())
        targets.append(target.item() if torch.is_tensor(target) else target)

    preds_b = np.array(predictions_before)
    preds_a = np.array(predictions_after)
    tgts = np.array(targets)
    return (
        {'rmse': compute_rmse(preds_a, tgts), 'score': compute_score(preds_a, tgts)},
        preds_b, preds_a
    )


def run_full_evaluation(
    ttt_model: TTTModel,
    test_dataset,
    rul_targets: np.ndarray,
    config: Config,
    scenario_name: str = "default"
) -> Dict:
    """完整评估：No-TTT vs Vanilla TTT"""
    device = get_device(config.device)
    save_dir = os.path.join(config.results_dir, scenario_name)
    os.makedirs(save_dir, exist_ok=True)

    # 将配置中的TTT超参数同步到模型
    ttt_model.ttt_lr = config.ttt.ttt_lr
    ttt_model.ttt_steps = config.ttt.ttt_steps
    ttt_model.adapt_last_n_layers = config.ttt.adapt_last_n_layers
    ttt_model.mask_ratio = config.ttt.mask_ratio

    print(f"\n{'='*60}")
    print(f"  Evaluation: {scenario_name}")
    print(f"  TTT: lr={ttt_model.ttt_lr}, steps={ttt_model.ttt_steps}, "
          f"layers={ttt_model.adapt_last_n_layers}, mask={ttt_model.mask_ratio}")
    print(f"{'='*60}")

    # 1. 无TTT
    print("\n  [1/2] No TTT (standard inference)...")
    no_ttt_metrics, preds_no_ttt = evaluate_no_ttt(ttt_model, test_dataset, device)
    print(f"        RMSE: {no_ttt_metrics['rmse']:.4f} | Score: {no_ttt_metrics['score']:.2f}")

    # 2. Vanilla TTT
    print("\n  [2/2] Vanilla TTT (masked reconstruction)...")
    ttt_metrics, _, preds_ttt = evaluate_ttt(ttt_model, test_dataset, device)
    print(f"        RMSE: {ttt_metrics['rmse']:.4f} | Score: {ttt_metrics['score']:.2f}")

    # ──────────── 汇总 ────────────
    print(f"\n{'─'*60}")
    print(f"  {'Method':<25} {'RMSE':>8}  {'Score':>12}")
    print(f"{'─'*60}")
    print(f"  {'No TTT':<25} {no_ttt_metrics['rmse']:>8.4f}  {no_ttt_metrics['score']:>12.2f}")
    print(f"  {'Vanilla TTT':<25} {ttt_metrics['rmse']:>8.4f}  {ttt_metrics['score']:>12.2f}")
    print(f"{'─'*60}")

    # 改善分析
    base_rmse = no_ttt_metrics['rmse']
    van_imp = (base_rmse - ttt_metrics['rmse']) / base_rmse * 100
    print(f"\n  TTT Improvement: {'+' if van_imp > 0 else ''}{van_imp:.2f}% "
          f"(RMSE {base_rmse:.4f} → {ttt_metrics['rmse']:.4f})")

    base_score = no_ttt_metrics['score']
    score_imp = (base_score - ttt_metrics['score']) / base_score * 100
    print(f"  Score Improvement: {'+' if score_imp > 0 else ''}{score_imp:.2f}% "
          f"({base_score:.2f} → {ttt_metrics['score']:.2f})")

    # ──────────── 逐引擎分析 ────────────
    targets = np.array([
        test_dataset[i]['rul_target'].item()
        if torch.is_tensor(test_dataset[i]['rul_target'])
        else test_dataset[i]['rul_target']
        for i in range(len(test_dataset))
    ])

    err_no_ttt = np.abs(preds_no_ttt - targets)
    err_ttt = np.abs(preds_ttt - targets)
    improve = err_no_ttt - err_ttt
    n = len(targets)
    print(f"\n  Per-Engine Analysis:")
    print(f"    TTT helps: {(improve > 0).sum()}/{n} engines "
          f"(avg error reduction: {improve.mean():.2f})")
    print(f"    Avg |error| No-TTT: {err_no_ttt.mean():.2f} → TTT: {err_ttt.mean():.2f}")

    # ──────────── 可视化 ────────────
    pred_dict = {
        'No TTT': preds_no_ttt,
        'Vanilla TTT': preds_ttt,
    }
    plot_rul_predictions(pred_dict, targets,
                         os.path.join(save_dir, 'rul_predictions.png'))
    plot_error_distribution(pred_dict, targets,
                            os.path.join(save_dir, 'error_distribution.png'))
    plot_adaptation_effect(preds_no_ttt, preds_ttt, targets,
                           os.path.join(save_dir, 'ttt_adaptation.png'),
                           title='Vanilla TTT Adaptation')

    # 保存结果
    results = {
        'no_ttt': no_ttt_metrics,
        'vanilla_ttt': ttt_metrics,
        'improvement_pct': van_imp,
        'score_improvement_pct': score_imp,
    }
    save_results(results, os.path.join(save_dir, 'metrics.json'))
    np.savez(os.path.join(save_dir, 'predictions.npz'),
             targets=targets, no_ttt=preds_no_ttt,
             vanilla_ttt=preds_ttt)

    return results
