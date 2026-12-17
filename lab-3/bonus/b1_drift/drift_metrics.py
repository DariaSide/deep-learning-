from __future__ import annotations

import torch
import torch.nn.functional as F


def _pairwise_squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_sq = (a * a).sum(dim=1, keepdim=True)
    b_sq = (b * b).sum(dim=1, keepdim=True).T
    cross = a @ b.T
    return (a_sq + b_sq - 2.0 * cross).clamp_min(0.0)


def mmd_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    gamma: float | None = None,
) -> torch.Tensor:
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) == 0 or Y.size(0) == 0:
        raise ValueError("Expected non-empty 2D samples with equal feature dimensions")
    if gamma is None:
        z = torch.cat((X, Y), dim=0)
        distances = _pairwise_squared_distances(z, z)
        i, j = torch.triu_indices(z.size(0), z.size(0), offset=1, device=z.device)
        median = distances[i, j].median()
        gamma = 1.0 / (2.0 * median.item()) if median.item() > 0 else 1.0
    k_xx = torch.exp(-gamma * _pairwise_squared_distances(X, X))
    k_xy = torch.exp(-gamma * _pairwise_squared_distances(X, Y))
    k_yy = torch.exp(-gamma * _pairwise_squared_distances(Y, Y))
    return (k_xx.mean() - 2 * k_xy.mean() + k_yy.mean()).clamp_min(0)


def cosine_centroid_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) == 0 or Y.size(0) == 0:
        raise ValueError("Expected non-empty 2D samples with equal feature dimensions")
    return (1 - F.cosine_similarity(X.mean(dim=0), Y.mean(dim=0), dim=0, eps=1e-12)).clamp(0, 2)


def sliced_wasserstein_distance(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_projections: int = 100,
    seed: int | None = None,
) -> torch.Tensor:
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) == 0 or Y.size(0) == 0:
        raise ValueError("Expected non-empty 2D samples with equal feature dimensions")
    if n_projections < 1:
        raise ValueError("n_projections must be positive")
    generator = None if seed is None else torch.Generator(device=X.device).manual_seed(int(seed))
    directions = torch.randn(n_projections, X.size(1), generator=generator, device=X.device, dtype=X.dtype)
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    px = (X @ directions.T).sort(dim=0).values
    py = (Y @ directions.T).sort(dim=0).values
    if X.size(0) != Y.size(0):
        grid = torch.linspace(0, 1, steps=max(X.size(0), Y.size(0)), device=X.device, dtype=X.dtype)
        px = _quantile_resample(px, grid)
        py = _quantile_resample(py, grid)
    return (px - py).abs().mean()


def _quantile_resample(
    sorted_values: torch.Tensor,
    quantile_grid: torch.Tensor,
) -> torch.Tensor:
    s = sorted_values.size(0)
    if s == 1:
        return sorted_values.expand(quantile_grid.size(0), -1)

    source_positions = torch.linspace(
        0.0, 1.0, steps=s, device=sorted_values.device, dtype=sorted_values.dtype
    )

    indices = torch.searchsorted(source_positions, quantile_grid)
    indices = indices.clamp(min=1, max=s - 1)

    left = indices - 1
    right = indices

    left_pos = source_positions[left]
    right_pos = source_positions[right]

    weights = (quantile_grid - left_pos) / (right_pos - left_pos)

    left_values = sorted_values[left]
    right_values = sorted_values[right]
    return left_values + weights.unsqueeze(1) * (right_values - left_values)
