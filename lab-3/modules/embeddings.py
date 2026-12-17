from __future__ import annotations

import math

import torch
import torch.nn as nn


def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len and d_model must be positive")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = positions * frequencies
    pe = torch.empty(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles[:, :d_model // 2])
    return pe


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len and d_model must be positive")
        self.max_len = max_len
        self.d_model = d_model
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError("sequence length exceeds max_len")
        return x + self.embedding.weight[:seq_len]


def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences must not be empty")
    max_len = max(map(len, sequences))
    input_ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for i, sequence in enumerate(sequences):
        size = len(sequence)
        if size:
            input_ids[i, :size] = torch.as_tensor(sequence, dtype=torch.long)
            attention_mask[i, :size] = True
    return input_ids, attention_mask


class TokenEmbeddingPipeline(nn.Module):
    _VALID_PE_TYPES = ("sinusoidal", "learnable")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int,
        pos_encoding: str = "sinusoidal",
        dropout: float = 0.1,
        layer_norm: bool = True,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Unknown positional encoding: {pos_encoding}")
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)
        else:
            self.pe = LearnablePositionalEmbedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        if seq_len > self.max_len:
            raise ValueError("sequence length exceeds max_len")
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        if self.pos_encoding == "sinusoidal":
            x = x + self.pe[:seq_len]
        else:
            x = self.pe(x)
        return self.dropout(self.layer_norm(x))
