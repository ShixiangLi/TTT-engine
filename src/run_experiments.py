"""
实验主入口：在CMAPSS数据集上运行TTT实验。

支持场景：
- 域内实验: FD001 (前70%生命周期 → 完整测试)
- 跨域实验: FD001 → FD002 (单工况 → 多工况)
- 超参搜索: TTT参数网格搜索
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.utils import set_seed

from src.experiments.intra_domain import run_intra_domain_experiment
from src.experiments.inter_domain import run_inter_domain_experiment


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vanilla TTT for Remaining Useful Life Prediction"
    )
    parser.add_argument('--scenario', type=str, default='all',
                        choices=['intra_domain', 'inter_domain', 'all',
                                 'hp_search', 'full'],
                        help='运行哪个实验')
    parser.add_argument('--data_dir', type=str, default='./cmapss')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--ttt_steps', type=int, default=10)
    parser.add_argument('--ttt_lr', type=float, default=1e-4)
    parser.add_argument('--adapt_layers', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=3)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--window_size', type=int, default=30)
    parser.add_argument('--quick', action='store_true',
                        help='使用精简网格加速超参搜索')
    return parser.parse_args()


def apply_args_to_config(args, config: Config):
    """将命令行参数应用到配置"""
    config.data.data_dir = args.data_dir
    config.data.window_size = args.window_size
    config.train.epochs = args.epochs
    config.train.batch_size = args.batch_size
    config.train.learning_rate = args.lr
    config.ttt.ttt_steps = args.ttt_steps
    config.ttt.ttt_lr = args.ttt_lr
    config.ttt.adapt_last_n_layers = args.adapt_layers
    config.model.d_model = args.d_model
    config.model.n_layers = args.n_layers
    config.model.n_heads = args.n_heads
    config.seed = args.seed
    config.device = args.device


def run_hp_search_from_checkpoint(config, scenario_prefix, subset_name, prepare_fn, **prepare_kwargs):
    """加载已训练模型的检查点，运行超参搜索"""
    import torch
    from src.models.transformer_backbone import RULTransformerModel
    from src.models.ttt_model import TTTModel
    from src.experiments.hyperparameter_search import run_hyperparameter_search
    from src.utils import get_device

    device = get_device(config.device)
    ckpt_path = os.path.join(config.checkpoint_dir, f'{scenario_prefix}_best.pth')

    if not os.path.exists(ckpt_path):
        print(f"  WARNING: No checkpoint found at {ckpt_path}")
        print(f"  Run main experiments first with --scenario all")
        return None

    model = RULTransformerModel(
        n_features=config.model.n_features, d_model=config.model.d_model,
        n_heads=config.model.n_heads, n_layers=config.model.n_layers,
        d_ff=config.model.d_ff, dropout=config.model.dropout,
        n_trend_classes=config.model.n_trend_classes
    ).to(device)

    ttt_model = TTTModel(
        model=model, ttt_lr=config.ttt.ttt_lr, ttt_steps=config.ttt.ttt_steps,
        mask_ratio=config.ttt.mask_ratio, lambda_aux=config.train.lambda_aux,
        adapt_last_n_layers=config.ttt.adapt_last_n_layers,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ttt_model.load_state_dict(ckpt['model_state_dict'])

    _, _, _, test_dataset, _ = prepare_fn(config, **prepare_kwargs)

    return run_hyperparameter_search(
        ttt_model, test_dataset, config,
        scenario_name=f"hp_search_{subset_name}",
        quick=hasattr(config, '_quick') and config._quick,
    )


def main():
    args = parse_args()
    config = Config()
    apply_args_to_config(args, config)

    if args.quick:
        config._quick = True

    set_seed(config.seed)

    print("\n" + "#" * 70)
    print("#")
    print("#  Vanilla TTT for Remaining Useful Life Prediction")
    print("#  with Scenario-Specific Optimal Hyperparameters")
    print("#")
    print("#" * 70)
    print(f"\n  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Data dir:  {config.data.data_dir}")
    print(f"  Device:    {config.device}")
    print(f"  Seed:      {config.seed}")
    print(f"  Scenario:  {args.scenario}")
    print(f"\n  Model: d_model={config.model.d_model}, layers={config.model.n_layers}, "
          f"heads={config.model.n_heads}")
    print(f"  Training: epochs={config.train.epochs}, lr={config.train.learning_rate}, "
          f"batch_size={config.train.batch_size}")
    print(f"  TTT defaults: lr={config.ttt.ttt_lr}, steps={config.ttt.ttt_steps}, "
          f"adapt_layers={config.ttt.adapt_last_n_layers}, mask={config.ttt.mask_ratio}")
    print(f"  (per-scenario overrides applied before evaluation)")

    all_results = {}
    need_main = args.scenario in ('intra_domain', 'inter_domain', 'all', 'full')

    # ──────────── 主实验 ────────────
    if need_main:
        if args.scenario in ('intra_domain', 'all', 'full'):
            all_results['intra_domain'] = run_intra_domain_experiment(config)

        if args.scenario in ('inter_domain', 'all', 'full'):
            all_results['inter_domain'] = run_inter_domain_experiment(config)

    # ──────────── 超参搜索 ────────────
    if args.scenario in ('hp_search', 'full'):
        from src.data_loader import prepare_intra_domain_data, prepare_inter_domain_data

        print("\n\n" + "=" * 70)
        print("  HYPERPARAMETER SEARCH")
        print("=" * 70)

        set_seed(config.seed)
        run_hp_search_from_checkpoint(
            config, "intra_domain_FD001", "intra",
            prepare_intra_domain_data, subset='FD001'
        )

        set_seed(config.seed)
        run_hp_search_from_checkpoint(
            config, "inter_domain_FD001_to_FD002", "inter",
            prepare_inter_domain_data, source='FD001', target='FD002'
        )

    # ──────────── 结果汇总 ────────────
    if all_results:
        print("\n\n" + "#" * 70)
        print("#  FINAL RESULTS SUMMARY")
        print("#" * 70)

        for scenario_name, scenario_results in all_results.items():
            print(f"\n  ── {scenario_name.upper()} ──")
            for method in ['no_ttt', 'vanilla_ttt']:
                if method in scenario_results:
                    m = scenario_results[method]
                    print(f"    {method:>15}: RMSE = {m['rmse']:.4f}, Score = {m['score']:.2f}")
            if 'improvement_pct' in scenario_results:
                print(f"    {'improvement':>15}: {scenario_results['improvement_pct']:+.2f}%")

        summary_path = os.path.join(config.results_dir, 'all_results.json')
        serializable = {}
        for k, v in all_results.items():
            serializable[k] = {}
            for k2, v2 in v.items():
                if isinstance(v2, dict):
                    serializable[k][k2] = {
                        k3: (v3.item() if hasattr(v3, 'item') else v3)
                        for k3, v3 in v2.items()
                    }
                else:
                    serializable[k][k2] = v2.item() if hasattr(v2, 'item') else v2

        with open(summary_path, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"\n  All results saved to: {summary_path}")

    print("\n" + "#" * 70)
    print("#  DONE")
    print("#" * 70 + "\n")


if __name__ == '__main__':
    main()
