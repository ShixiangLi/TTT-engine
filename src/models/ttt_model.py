"""
测试时训练(TTT)模型封装。

基于 TTT (Sun et al., 2020) 和 TTT-MAE (Gandelsman et al., 2022)。
测试时通过掩码重建任务自适应，使模型适应每台测试引擎的数据分布。

关键超参数（按场景设置）：
- ttt_lr: TTT适应学习率
- ttt_steps: 每台引擎的梯度更新步数
- adapt_last_n_layers: 适应的编码器层数
- mask_ratio: 特征掩码比例
"""

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.transformer_backbone import RULTransformerModel


class TTTModel(nn.Module):
    """
    TTT封装器：包装RUL Transformer模型。

    训练阶段：标准的 RUL + 退化趋势 联合预测。
    测试阶段：先通过掩码重建适应，再做RUL预测。
    """

    def __init__(
        self,
        model: RULTransformerModel,
        ttt_lr: float = 1e-4,
        ttt_steps: int = 10,
        mask_ratio: float = 0.4,
        lambda_aux: float = 0.3,
        adapt_last_n_layers: int = 3,
    ):
        super().__init__()
        self.model = model
        self.ttt_lr = ttt_lr
        self.ttt_steps = ttt_steps
        self.mask_ratio = mask_ratio
        self.lambda_aux = lambda_aux
        self.adapt_last_n_layers = adapt_last_n_layers

        self._original_state = None

    def save_original_state(self):
        """保存模型权重快照（TTT适应前）"""
        self._original_state = copy.deepcopy(self.state_dict())

    def restore_original_state(self):
        """恢复模型权重（每台引擎适应后重置）"""
        if self._original_state is not None:
            self.load_state_dict(self._original_state)

    def _get_ttt_params(self):
        """获取TTT更新的参数：最后N层编码器 + 重建头"""
        params = list(self.model.backbone.get_last_n_layers_params(self.adapt_last_n_layers))
        params.extend(self.model.recon_head.parameters())
        return params

    # ──────────── 训练 ────────────

    def training_forward(self, x: torch.Tensor):
        """训练前向：RUL + 趋势联合预测"""
        rul_pred, trend_logits, cls_output, _ = self.model(x)
        return rul_pred, trend_logits, cls_output

    @staticmethod
    def compute_rul_loss(rul_pred, rul_target):
        return F.mse_loss(rul_pred.squeeze(-1), rul_target.squeeze(-1))

    @staticmethod
    def compute_trend_loss(trend_logits, trend_target):
        return F.cross_entropy(trend_logits, trend_target.squeeze(-1))

    def compute_training_loss(self, rul_pred, rul_target, trend_logits, trend_target):
        l_rul = self.compute_rul_loss(rul_pred, rul_target)
        l_trend = self.compute_trend_loss(trend_logits, trend_target)
        total = l_rul + self.lambda_aux * l_trend
        return total, {
            'total': total.item(), 'rul': l_rul.item(), 'trend': l_trend.item(),
        }

    # ──────────── 测试时训练 ────────────

    def ttt_adapt(self, test_windows: torch.Tensor, n_steps: Optional[int] = None):
        """
        TTT适应：掩码重建自适应。

        每步操作：
        1. 从引擎窗口中随机采样一个batch
        2. 随机掩码特征
        3. 重建被掩码的特征
        4. 梯度下降更新编码器（最后N层）+ 重建头
        """
        if n_steps is None:
            n_steps = self.ttt_steps

        params = self._get_ttt_params()
        optimizer = torch.optim.Adam(params, lr=self.ttt_lr)
        self.model.train()
        batch_size = min(64, test_windows.size(0))

        for step in range(n_steps):
            if test_windows.size(0) > batch_size:
                idx = torch.randperm(test_windows.size(0))[:batch_size]
                batch = test_windows[idx]
            else:
                batch = test_windows

            mask = torch.bernoulli(torch.full_like(batch, self.mask_ratio))
            masked_input = batch * (1 - mask)
            reconstructed, _ = self.model.reconstruct(masked_input, mask)

            recon_loss = F.mse_loss(reconstructed * mask, batch * mask)

            optimizer.zero_grad()
            recon_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        self.model.eval()

    # ──────────── 推理 ────────────

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """标准推理（无TTT）"""
        self.model.eval()
        return self.model.predict_rul(x)

    def predict_with_ttt(self, last_window, full_sequence):
        """TTT适应后推理"""
        rul_before = self.predict(last_window)
        self.save_original_state()
        self.ttt_adapt(full_sequence)
        self.model.eval()
        with torch.no_grad():
            rul_after = self.model.predict_rul(last_window)
        self.restore_original_state()
        return rul_before, rul_after
