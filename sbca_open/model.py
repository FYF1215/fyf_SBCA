from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .encoders import AcousticEncoder, SemanticEncoder
from .sbca import SBCA


class SBCAClassifier(nn.Module):

    def __init__(
        self,
        semantic_encoder: SemanticEncoder,
        audio_encoder: Optional[AcousticEncoder] = None,
        dim: int = 512,
        heads: int = 8,
        fusion_hidden: int = 256,
        dropout: float = 0.3,
        num_classes: int = 2,
        gamma: float = 0.10,
        prior_scale: float = 1.0,
        learnable_gamma: bool = True,
        use_prior: bool = True,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.semantic_encoder = semantic_encoder
        self.audio_encoder = (
            audio_encoder if audio_encoder is not None else AcousticEncoder(dim=dim)
        )
        self.sbca = SBCA(
            dim=dim,
            heads=heads,
            gamma=gamma,
            prior_scale=prior_scale,
            learnable_gamma=learnable_gamma,
            use_prior=use_prior,
            use_gate=use_gate,
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * dim, fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(
        self,
        mel: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        acoustic_times: torch.Tensor,
        semantic_times: torch.Tensor,
    ) -> torch.Tensor:

        acoustic_tokens = self.audio_encoder(mel)
        semantic_tokens = self.semantic_encoder(input_ids, attention_mask)
        coupled = self.sbca(
            acoustic_tokens,
            semantic_tokens,
            acoustic_times,
            semantic_times,
            text_padding_mask=attention_mask == 0,
        )


        acoustic_summary = coupled.acoustic.mean(dim=1)
        semantic_summary = coupled.semantic[:, 0, :]
        fused = torch.cat([acoustic_summary, semantic_summary], dim=-1)
        return self.classifier(fused)
