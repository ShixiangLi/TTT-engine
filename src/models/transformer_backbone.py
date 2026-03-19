"""
Transformer骨干网络用于RUL预测。

架构：
    输入 (W×D) → 线性投影 → 位置编码 →
    Transformer编码器 → [CLS] token → RUL头 / 趋势头
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding for sequence positions."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            x + positional encoding [B, T, D]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class RULTransformerBackbone(nn.Module):
    """
    Transformer Encoder backbone for RUL prediction.
    
    Prepends a learnable [CLS] token to the input sequence.
    The [CLS] token's output representation is used for prediction.
    """

    def __init__(
        self,
        n_features: int = 14,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 500
    ):
        super().__init__()

        self.d_model = d_model
        self.n_layers = n_layers

        # Input projection: from sensor features to d_model
        self.input_proj = nn.Sequential(
            nn.Linear(n_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Positional encoding (max_len + 1 for CLS)
        self.pos_encoding = LearnablePositionalEncoding(d_model, max_len + 1, dropout)

        # Transformer encoder layers (stored individually for selective TTT)
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True  # Pre-norm for better training stability
            )
            for _ in range(n_layers)
        ])

        # Layer norm on output
        self.output_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the transformer encoder.
        
        Args:
            x: Input tensor [B, W, D] (batch, window, features)
            
        Returns:
            cls_output: [CLS] token representation [B, d_model]
            seq_output: Full sequence output [B, W, d_model]
        """
        B = x.size(0)

        # Project input features to d_model dimension
        x = self.input_proj(x)  # [B, W, d_model]

        # Prepend [CLS] token
        cls = self.cls_token.expand(B, -1, -1)  # [B, 1, d_model]
        x = torch.cat([cls, x], dim=1)  # [B, W+1, d_model]

        # Add positional encoding
        x = self.pos_encoding(x)  # [B, W+1, d_model]

        # Transformer encoder layers
        for layer in self.encoder_layers:
            x = layer(x)  # [B, W+1, d_model]

        x = self.output_norm(x)

        cls_output = x[:, 0, :]    # [B, d_model] - CLS token
        seq_output = x[:, 1:, :]   # [B, W, d_model] - sequence tokens

        return cls_output, seq_output

    def get_last_n_layers_params(self, n: int = 1):
        """Get parameters of the last N encoder layers (for selective TTT)."""
        params = []
        for layer in self.encoder_layers[-n:]:
            params.extend(layer.parameters())
        return params

    def get_frozen_layers_params(self, n_adapt: int = 1):
        """Get parameters of layers that should be frozen during TTT."""
        params = []
        n_freeze = self.n_layers - n_adapt
        for layer in self.encoder_layers[:n_freeze]:
            params.extend(layer.parameters())
        # Also include input_proj, cls_token, pos_encoding
        params.extend(self.input_proj.parameters())
        params.append(self.cls_token)
        params.extend(self.pos_encoding.parameters())
        return params


class RULHead(nn.Module):
    """Prediction head for RUL regression."""
    
    def __init__(self, d_model: int = 64, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, cls_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_output: [B, d_model]
        Returns:
            rul_pred: [B, 1] (non-negative via ReLU)
        """
        return F.relu(self.mlp(cls_output))  # ReLU ensures non-negative RUL


class DegradationTrendHead(nn.Module):
    """
    Auxiliary head for degradation trend classification.
    Predicts: accelerating (2), stable (1), decelerating (0).
    """

    def __init__(self, d_model: int = 64, hidden_dim: int = 64,
                 n_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes)
        )

    def forward(self, cls_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cls_output: [B, d_model]
        Returns:
            trend_logits: [B, n_classes]
        """
        return self.mlp(cls_output)


class MaskedReconstructionHead(nn.Module):
    """
    Head for vanilla TTT: reconstruct masked sensor features.
    Used to reconstruct the original input from the sequence output.
    """

    def __init__(self, d_model: int = 64, n_features: int = 14, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_features)
        )

    def forward(self, seq_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            seq_output: [B, W, d_model]
        Returns:
            reconstructed: [B, W, n_features]
        """
        return self.proj(seq_output)


class RULTransformerModel(nn.Module):
    """
    Full model combining backbone + prediction heads.
    
    Components:
        - Transformer backbone (shared encoder)
        - RUL prediction head (primary task)
        - Degradation trend head (auxiliary task for DP-TTT)
        - Masked reconstruction head (auxiliary task for vanilla TTT)
    """

    def __init__(
        self,
        n_features: int = 14,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        n_trend_classes: int = 3
    ):
        super().__init__()

        self.backbone = RULTransformerBackbone(
            n_features=n_features,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            dropout=dropout
        )

        self.rul_head = RULHead(d_model, hidden_dim=128, dropout=dropout)
        self.trend_head = DegradationTrendHead(d_model, hidden_dim=64,
                                                n_classes=n_trend_classes, dropout=dropout)
        self.recon_head = MaskedReconstructionHead(d_model, n_features, dropout=dropout)

        self.n_features = n_features
        self.d_model = d_model

    def forward(self, x: torch.Tensor):
        """
        Full forward pass.
        
        Args:
            x: [B, W, n_features]
        Returns:
            rul_pred: [B, 1]
            trend_logits: [B, n_trend_classes]
            cls_output: [B, d_model]
            seq_output: [B, W, d_model]
        """
        cls_output, seq_output = self.backbone(x)
        rul_pred = self.rul_head(cls_output)
        trend_logits = self.trend_head(cls_output)
        return rul_pred, trend_logits, cls_output, seq_output

    def predict_rul(self, x: torch.Tensor) -> torch.Tensor:
        """Only predict RUL (for inference without auxiliary tasks)."""
        cls_output, _ = self.backbone(x)
        return self.rul_head(cls_output)

    def reconstruct(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Forward pass for masked reconstruction (vanilla TTT).
        
        Args:
            x: [B, W, n_features] - input with some features masked to 0
            mask: [B, W, n_features] - binary mask (1 = masked, 0 = visible)
        Returns:
            reconstructed: [B, W, n_features]
            seq_output: [B, W, d_model]
        """
        _, seq_output = self.backbone(x)
        reconstructed = self.recon_head(seq_output)
        return reconstructed, seq_output
