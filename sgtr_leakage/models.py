"""Unidirectional LSTM and causal temporal convolutional network (TCN), both many-to-many."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


class CausalLSTM(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.lstm(x)
        return self.output(hidden)


class LeftPaddedConv1d(nn.Conv1d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )
        self.left_padding = (kernel_size - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left_padding, 0)))


class PerTimeLayerNorm(nn.Module):
    """Normalize channels independently at each time, without temporal mixing."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CausalResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = LeftPaddedConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = LeftPaddedConv1d(channels, channels, kernel_size, dilation)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.norm1 = PerTimeLayerNorm(channels)
        self.norm2 = PerTimeLayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.dropout(self.activation(x))
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.dropout(self.activation(x))
        return self.activation(x + residual)


class CausalTCN(nn.Module):
    def __init__(
        self,
        input_size: int,
        channels: int,
        kernel_size: int,
        dropout: float,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_size, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                CausalResidualBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.output = nn.Conv1d(channels, 1, kernel_size=1)
        self.dilations = tuple(dilations)
        self.kernel_size = kernel_size

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x.transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        return self.output(x).transpose(1, 2)


def build_deep_model(
    model_name: str,
    candidate: Mapping[str, Any],
    *,
    input_size: int = 34,
    dilations: Sequence[int] = (1, 2, 4, 8, 16),
) -> nn.Module:
    if model_name == "lstm":
        return CausalLSTM(
            input_size=input_size,
            hidden_size=int(candidate["hidden_size"]),
            num_layers=int(candidate["num_layers"]),
            dropout=float(candidate["dropout"]),
        )
    if model_name == "tcn":
        model = CausalTCN(
            input_size=input_size,
            channels=int(candidate["channels"]),
            kernel_size=int(candidate["kernel_size"]),
            dropout=float(candidate["dropout"]),
            dilations=dilations,
        )
        if model.receptive_field < 34:
            raise ValueError(
                f"TCN receptive field {model.receptive_field} does not cover 34 steps"
            )
        return model
    raise ValueError(f"Unknown deep model: {model_name}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    error = (prediction - target).square().squeeze(-1)
    weights = mask.to(error.dtype)
    return (error * weights).sum() / weights.sum().clamp_min(1.0)
