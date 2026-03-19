"""
实验1：域内RUL预测。
在FD001前70%生命周期上训练，在完整FD001测试集上评估。
"""

import sys
from src.config import Config
from src.data_loader import prepare_intra_domain_data, create_dataloader
from src.train import train_model
from src.evaluate import run_full_evaluation
from src.utils import set_seed, get_device


def run_intra_domain_experiment(config: Config):
    set_seed(config.seed)
    scenario = "intra_domain_FD001"

    print("\n" + "=" * 70)
    print("  EXPERIMENT 1: Intra-Domain RUL Prediction")
    print(f"  Training data: first {config.data.intra_domain_train_fraction*100:.0f}% lifecycle")
    print("  Challenge: Extrapolation to late-degradation states")
    print("=" * 70)

    print("\n[Step 1] Preparing data...")
    train_dataset, val_dataset, scaler, test_dataset, rul_targets = \
        prepare_intra_domain_data(config, subset='FD001')

    train_loader = create_dataloader(train_dataset, config.train.batch_size, shuffle=True, num_workers=4)
    val_loader = create_dataloader(val_dataset, config.train.batch_size, shuffle=False, num_workers=4)

    print("\n[Step 2] Training model...")
    ttt_model = train_model(config, train_loader, val_loader, scenario_name=scenario)

    # 场景最优TTT超参数（来自超参搜索）
    config.ttt.ttt_lr = 5e-4
    config.ttt.ttt_steps = 20
    config.ttt.adapt_last_n_layers = 2
    print(f"\n  [TTT Config] lr={config.ttt.ttt_lr}, steps={config.ttt.ttt_steps}, "
          f"layers={config.ttt.adapt_last_n_layers}")

    print("\n[Step 3] Evaluating...")
    results = run_full_evaluation(ttt_model, test_dataset, rul_targets, config, scenario_name=scenario)

    print("\n" + "=" * 70)
    print("  EXPERIMENT 1 COMPLETE")
    print("=" * 70)
    return results


if __name__ == '__main__':
    config = Config()
    if len(sys.argv) > 1:
        config.data.data_dir = sys.argv[1]
    run_intra_domain_experiment(config)
