from __future__ import annotations

import torch

from modules.transformer import TransformerEncoder

_VALID_POOLING: frozenset[str] = frozenset({"mean", "cls"})


def extract_embeddings(
    model: TransformerEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str = "mean",
) -> torch.Tensor:
    if pooling not in ("mean", "cls"):
        raise ValueError(f"Unknown pooling: {pooling}")
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            hidden = model(input_ids, attention_mask)
            if pooling == "cls":
                result = hidden[:, 0, :]
            else:
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                result = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            return result.detach()
    finally:
        model.train(was_training)
