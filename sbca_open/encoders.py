from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class ChannelAttention(nn.Module):

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=(2, 3))
        maximum = x.amax(dim=(2, 3))

        weights = torch.sigmoid(self.mlp(average) + self.mlp(maximum))
        return x * weights[:, :, None, None]


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("spatial attention needs an odd kernel size")
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        descriptors = torch.cat([average, maximum], dim=1)
        weights = torch.sigmoid(self.conv(descriptors))
        return x * weights


class TimeFrequencyAttention(nn.Module):

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class BasicBlock(nn.Module):

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_planes, planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class TFAResNet18(nn.Module):

    def __init__(
        self,
        in_channels: int = 1,
        widths: Sequence[int] = (64, 128, 256, 512),
        blocks: Sequence[int] = (2, 2, 2, 2),
        tfa_reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:
        super().__init__()
        if len(widths) != 4 or len(blocks) != 4:
            raise ValueError("widths and blocks must each contain four stages")

        self.in_channels = in_channels
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, widths[0], kernel_size=7, stride=2, padding=3, bias=False
            ),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        stages = []
        in_planes = widths[0]
        for stage_index, (planes, num_blocks) in enumerate(zip(widths, blocks)):
            stride = 1 if stage_index == 0 else 2
            stage = []
            for block_index in range(num_blocks):
                stage.append(
                    BasicBlock(
                        in_planes if block_index == 0 else planes,
                        planes,
                        stride=stride if block_index == 0 else 1,
                    )
                )
            stages.append(nn.Sequential(*stage))
            in_planes = planes
        self.stages = nn.ModuleList(stages)
        self.tfa = nn.ModuleList(
            [
                TimeFrequencyAttention(planes, tfa_reduction, spatial_kernel)
                for planes in widths
            ]
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        for stage in self.stages:
            for block in stage:
                nn.init.zeros_(block.bn2.weight)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        if mel.ndim != 4 or mel.shape[1] != self.in_channels:
            raise ValueError(
                f"mel must have shape (batch, {self.in_channels}, n_mels, n_frames)"
            )
        x = self.stem(mel)
        x = self.maxpool(x)
        for stage, attention in zip(self.stages, self.tfa):
            x = stage(x)
            x = attention(x)
        return x


class AcousticEncoder(nn.Module):

    def __init__(
        self,
        dim: int = 512,
        in_channels: int = 1,
        widths: Sequence[int] = (64, 128, 256, 512),
        blocks: Sequence[int] = (2, 2, 2, 2),
        tfa_reduction: int = 16,
        spatial_kernel: int = 7,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.backbone = TFAResNet18(
            in_channels=in_channels,
            widths=widths,
            blocks=blocks,
            tfa_reduction=tfa_reduction,
            spatial_kernel=spatial_kernel,
        )
        self.token_proj = nn.Linear(widths[-1], dim)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone(mel)
        batch, channels, n_freq, n_time = feature_map.shape

        tokens = feature_map.permute(0, 3, 2, 1).reshape(
            batch, n_time * n_freq, channels
        )
        return F.relu(self.token_proj(tokens))


def apply_layer_adaptive_freeze(
    bert: nn.Module, freeze_depth: int, freeze_embeddings: bool = True
) -> None:

    layers = bert.encoder.layer
    if not 0 <= freeze_depth <= len(layers):
        raise ValueError(
            f"freeze_depth must be in [0, {len(layers)}], got {freeze_depth}"
        )
    if freeze_embeddings:
        for parameter in bert.embeddings.parameters():
            parameter.requires_grad = False
    for index, layer in enumerate(layers):
        layer.requires_grad_(index >= freeze_depth)


class SemanticEncoder(nn.Module):

    def __init__(
        self,
        bert: nn.Module,
        dim: int = 512,
        freeze_depth: Optional[int] = 6,
        freeze_embeddings: bool = True,
    ) -> None:
        super().__init__()
        if not hasattr(bert, "config") or not hasattr(bert.config, "hidden_size"):
            raise TypeError("bert must expose config.hidden_size")
        self.bert = bert
        self.proj = nn.Linear(int(bert.config.hidden_size), dim)
        if freeze_depth is not None:
            apply_layer_adaptive_freeze(bert, freeze_depth, freeze_embeddings)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None and isinstance(outputs, (tuple, list)):
            hidden = outputs[0]
        if hidden is None:
            raise TypeError("bert output must contain last_hidden_state")
        return F.relu(self.proj(hidden))
