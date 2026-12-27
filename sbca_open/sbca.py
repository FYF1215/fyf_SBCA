from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class TemporalLocalityPrior(nn.Module):

    def __init__(self, gamma: float = 0.10, learnable: bool = True) -> None:
        super().__init__()
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        log_gamma = torch.tensor(math.log(float(gamma)), dtype=torch.float32)
        self.learnable = learnable
        if learnable:
            self.log_gamma = nn.Parameter(log_gamma)
        else:
            self.register_buffer("log_gamma", log_gamma)

    @property
    def gamma(self) -> torch.Tensor:
        return self.log_gamma.exp()

    def forward(
        self, query_times: torch.Tensor, key_times: torch.Tensor
    ) -> torch.Tensor:

        if query_times.ndim != 2 or key_times.ndim != 2:
            raise ValueError("timestamps must have shape (batch, n_tokens)")
        if query_times.shape[0] != key_times.shape[0]:
            raise ValueError("query and key timestamps need the same batch size")
        delta = query_times.unsqueeze(2) - key_times.unsqueeze(1)
        return -delta.square() / (2.0 * self.gamma.square())


class BiasedMultiheadAttention(nn.Module):

    def __init__(self, dim: int, heads: int = 8) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("query, key and value must be rank-3 tensors")
        batch, n_query, dim = query.shape
        n_key = key.shape[1]
        if dim != self.dim or key.shape[0] != batch or key.shape[2] != dim:
            raise ValueError("incompatible attention tensor shapes")
        if value.shape != key.shape:
            raise ValueError("key and value must have the same shape")

        q = self.q_proj(query).view(
            batch, n_query, self.heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(key).view(
            batch, n_key, self.heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(value).view(
            batch, n_key, self.heads, self.head_dim
        ).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if bias is not None:
            if bias.shape != (batch, n_query, n_key):
                raise ValueError(
                    "bias must have shape (batch, n_query, n_key), "
                    f"got {tuple(bias.shape)}"
                )
            scores = scores + bias.unsqueeze(1)
        if key_padding_mask is not None:
            if key_padding_mask.dtype != torch.bool:
                raise TypeError("key_padding_mask must be a boolean tensor")
            if key_padding_mask.shape != (batch, n_key):
                raise ValueError("key_padding_mask has an unexpected shape")
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )

        weights = torch.softmax(scores, dim=-1)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(batch, n_query, dim)
        return self.out_proj(context), weights


@dataclass
class SBCAOutput:

    acoustic: torch.Tensor
    semantic: torch.Tensor
    s2a_attention: Optional[torch.Tensor] = None
    a2s_attention: Optional[torch.Tensor] = None


class SBCA(nn.Module):

    def __init__(
        self,
        dim: int = 512,
        heads: int = 8,
        gamma: float = 0.10,
        prior_scale: float = 1.0,
        learnable_gamma: bool = True,
        use_prior: bool = True,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        if prior_scale < 0:
            raise ValueError("prior_scale must be non-negative")
        self.dim = dim
        self.prior_scale = float(prior_scale)
        self.use_prior = use_prior
        self.use_gate = use_gate

        self.proj_a = nn.Linear(dim, dim, bias=False)
        self.proj_s = nn.Linear(dim, dim, bias=False)
        self.s2a = BiasedMultiheadAttention(dim, heads)
        self.a2s = BiasedMultiheadAttention(dim, heads)
        self.prior = (
            TemporalLocalityPrior(gamma, learnable=learnable_gamma)
            if use_prior
            else None
        )
        self.gate = nn.Linear(2 * dim, dim) if use_gate else None
        self.norm_a = nn.LayerNorm(dim)
        self.norm_s = nn.LayerNorm(dim)

    def forward(
        self,
        acoustic_tokens: torch.Tensor,
        semantic_tokens: torch.Tensor,
        acoustic_times: torch.Tensor,
        semantic_times: torch.Tensor,
        text_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> SBCAOutput:

        if acoustic_tokens.ndim != 3 or semantic_tokens.ndim != 3:
            raise ValueError("token tensors must be rank 3")
        batch, n_acoustic, token_dim = acoustic_tokens.shape
        if token_dim != self.dim:
            raise ValueError(f"expected token width {self.dim}, got {token_dim}")
        if semantic_tokens.shape[0] != batch or semantic_tokens.shape[2] != self.dim:
            raise ValueError("acoustic and semantic token shapes are incompatible")
        n_semantic = semantic_tokens.shape[1]

        projected_a = self.proj_a(acoustic_tokens)
        projected_s = self.proj_s(semantic_tokens)

        if self.prior is not None:
            bias_s2a = self.prior_scale * self.prior(
                semantic_times, acoustic_times
            )

            bias_a2s = bias_s2a.transpose(1, 2)
        else:
            bias_s2a = None
            bias_a2s = None

        coupled_s2a, weights_s2a = self.s2a(
            projected_s,
            projected_a,
            projected_a,
            bias=bias_s2a,
        )
        coupled_a2s, weights_a2s = self.a2s(
            projected_a,
            projected_s,
            projected_s,
            bias=bias_a2s,
            key_padding_mask=text_padding_mask,
        )

        if self.gate is not None:
            gate_a = torch.sigmoid(
                self.gate(torch.cat([projected_a, coupled_a2s], dim=-1))
            )
            gate_s = torch.sigmoid(
                self.gate(torch.cat([projected_s, coupled_s2a], dim=-1))
            )
        else:
            gate_a = torch.ones_like(projected_a)
            gate_s = torch.ones_like(projected_s)

        enhanced_a = self.norm_a(acoustic_tokens + gate_a * coupled_a2s)
        enhanced_s = self.norm_s(semantic_tokens + gate_s * coupled_s2a)
        return SBCAOutput(
            acoustic=enhanced_a,
            semantic=enhanced_s,
            s2a_attention=weights_s2a if return_attention else None,
            a2s_attention=weights_a2s if return_attention else None,
        )
