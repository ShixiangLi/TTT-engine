# TTT-RUL: 测试时训练用于剩余使用寿命预测

基于 Vanilla TTT（Test-Time Training）的涡扇发动机剩余使用寿命（RUL）预测方法。在测试时通过掩码重建自监督任务自适应，使模型适应每台测试引擎的数据分布，提升RUL预测精度。

## 方法概述

### 模型架构

```
输入 (W×D) → 线性投影 → 位置编码 → Transformer编码器 → [CLS] token
                                                          ├── RUL预测头 → RUL值
                                                          ├── 趋势预测头 → 退化趋势
                                                          └── 重建头 → 特征重建（TTT用）
```

### 训练阶段

- **损失函数**: RUL预测损失 (MSE) + 退化趋势辅助损失 (CrossEntropy)
- **重建头不参与训练**：保持随机初始化，确保测试时有充足的适应信号

### 测试时训练（TTT）

对每台测试引擎：
1. 保存模型权重快照
2. 用该引擎的全部窗口数据进行掩码重建适应
3. 用适应后的模型预测RUL
4. 恢复模型权重（引擎间互不影响）

## 实验结果

在 C-MAPSS 数据集上的表现：

| 场景 | No-TTT RMSE | TTT RMSE | RMSE提升 | Score提升 |
|------|-------------|----------|----------|----------|
| **域内** (FD001) | 21.31 | **20.04** | +5.97% | +15.88% |
| **跨域** (FD001→FD002) | 35.47 | **33.26** | +6.21% | +0.68% |

### 场景最优超参数

| 参数 | 域内 (Intra) | 跨域 (Inter) |
|------|-------------|-------------|
| TTT学习率 | 5e-4 | 5e-4 |
| TTT步数 | 20 | 10 |
| 适应层数 | 2 | 2 |
| 掩码比例 | 0.4 | 0.4 |

## 项目结构

```
src/
├── config.py                          # 配置文件
├── data_loader.py                     # CMAPSS数据加载与预处理
├── train.py                           # 训练流水线
├── evaluate.py                        # 评估流水线（No-TTT vs Vanilla TTT）
├── run_experiments.py                 # 实验主入口
├── utils.py                           # 工具函数（指标、可视化）
├── models/
│   ├── transformer_backbone.py        # Transformer骨干网络
│   └── ttt_model.py                   # TTT模型封装
└── experiments/
    ├── intra_domain.py                # 实验1：域内RUL预测
    ├── inter_domain.py                # 实验2：跨域RUL预测
    └── hyperparameter_search.py       # TTT超参数网格搜索
```

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch 1.10+
- numpy, pandas, scikit-learn, matplotlib, tqdm

### 数据准备

下载 [C-MAPSS 数据集](https://data.nasa.gov/Aerospace/CMAPSS-Jet-Engine-Simulated-Data/ff5v-kuh6) 并解压到 `./cmapss/` 目录。

### 运行实验

```bash
# 运行全部实验（域内 + 跨域）
python src/run_experiments.py --scenario all --data_dir ./cmapss

# 仅运行域内实验
python src/run_experiments.py --scenario intra_domain

# 仅运行跨域实验
python src/run_experiments.py --scenario inter_domain

# 运行超参数搜索（需要先运行主实验生成checkpoint）
python src/run_experiments.py --scenario hp_search
```

### 常用参数

```bash
--epochs 100        # 训练轮数
--batch_size 256    # 批大小
--lr 1e-3           # 训练学习率
--d_model 64        # 模型维度
--n_layers 3        # 编码器层数
--seed 42           # 随机种子
--device cuda       # 设备
```

## 输出

- `./results/` — 评估指标、预测图、误差分布图
- `./checkpoints/` — 模型检查点
