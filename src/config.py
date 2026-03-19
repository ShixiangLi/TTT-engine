"""
配置文件：集中管理所有超参数。
"""

from dataclasses import dataclass, field
from typing import List
import os


@dataclass
class DataConfig:
    """数据预处理配置"""
    data_dir: str = "./cmapss"
    window_size: int = 30
    max_rul: int = 125
    train_ratio: float = 0.8
    selected_sensors: List[int] = field(default_factory=lambda: [
        2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21
    ])  # 14个信息量大的传感器 (1-indexed)
    selected_operating: List[int] = field(default_factory=lambda: [0, 1, 2])
    intra_domain_train_fraction: float = 0.7


@dataclass
class ModelConfig:
    """Transformer模型配置"""
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.1
    n_features: int = 14
    n_trend_classes: int = 3


@dataclass
class TrainConfig:
    """训练配置"""
    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 20
    lambda_aux: float = 0.3  # 退化趋势辅助损失权重
    grad_clip: float = 1.0


@dataclass
class TTTConfig:
    """测试时训练(TTT)配置"""
    ttt_lr: float = 1e-4
    ttt_steps: int = 10
    mask_ratio: float = 0.4
    adapt_last_n_layers: int = 3


@dataclass
class Config:
    """总配置"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ttt: TTTConfig = field(default_factory=TTTConfig)

    seed: int = 42
    device: str = "cuda"
    results_dir: str = "./results"
    checkpoint_dir: str = "./checkpoints"

    def __post_init__(self):
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
