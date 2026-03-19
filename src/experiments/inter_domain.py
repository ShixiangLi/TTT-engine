"""
实验2：跨域RUL预测。
在FD001（单工况）上训练，在FD002（6种工况）上评估。
"""

import sys
from src.config import Config
from src.data_loader import prepare_inter_domain_data, create_dataloader
from src.train import train_model
from src.evaluate import run_full_evaluation
from src.utils import set_seed, get_device


def run_inter_domain_experiment(config: Config):
    set_seed(config.seed)
    scenario = "inter_domain_FD001_to_FD002"

    print("\n" + "=" * 70)
    print("  EXPERIMENT 2: Inter-Domain RUL Prediction")
    print("  Source: FD001 → Target: FD002 (6 operating conditions)")
    print("  Challenge: Adaptation to unseen operating conditions")
    print("=" * 70)

    print("\n[Step 1] Preparing data...")
    train_dataset, val_dataset, scaler, test_dataset, rul_targets = \
        prepare_inter_domain_data(config, source='FD001', target='FD002')

    train_loader = create_dataloader(train_dataset, config.train.batch_size, shuffle=True, num_workers=4)
    val_loader = create_dataloader(val_dataset, config.train.batch_size, shuffle=False, num_workers=4)

    print("\n[Step 2] Training model on source domain (FD001)...")
    ttt_model = train_model(config, train_loader, val_loader, scenario_name=scenario)

    # 场景最优TTT超参数（来自超参搜索）
    config.ttt.ttt_lr = 0.0005
    config.ttt.ttt_steps = 10
    config.ttt.adapt_last_n_layers = 2
    print(f"\n  [TTT Config] lr={config.ttt.ttt_lr}, steps={config.ttt.ttt_steps}, "
          f"layers={config.ttt.adapt_last_n_layers}")

    print("\n[Step 3] Evaluating on target domain (FD002)...")
    results = run_full_evaluation(ttt_model, test_dataset, rul_targets, config, scenario_name=scenario)

    print("\n" + "=" * 70)
    print("  EXPERIMENT 2 COMPLETE")
    print("=" * 70)
    return results


if __name__ == '__main__':
    config = Config()
    if len(sys.argv) > 1:
        config.data.data_dir = sys.argv[1]
    run_inter_domain_experiment(config)
