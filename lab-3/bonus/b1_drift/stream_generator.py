from __future__ import annotations

import torch

_VALID_DRIFT_TYPES: frozenset[str] = frozenset(
    {"mean_shift", "variance_change", "component_swap"}
)


class SyntheticDriftStream:
    def __init__(self, d: int, n_components: int = 3, seed: int = 42) -> None:
        if d < 1:
            raise ValueError(f"d must be >= 1, got {d}")
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")

        self.d = d
        self.n_components = n_components
        self.seed = seed

        generator = torch.Generator().manual_seed(seed)


        self._means = torch.randn(n_components, d, generator=generator) * 2.0
        self._stds = (
            torch.rand(n_components, d, generator=generator) * 0.5 + 0.5
        )
        weights = torch.rand(n_components, generator=generator) + 0.1
        self._weights = weights / weights.sum()

    def _sample_gmm(
        self,
        n: int,
        means: torch.Tensor,
        stds: torch.Tensor,
        weights: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        component_ids = torch.multinomial(
            weights, n, replacement=True, generator=generator
        )
        noise = torch.randn(n, self.d, generator=generator)
        return means[component_ids] + noise * stds[component_ids]

    def generate(
        self,
        n_before: int,
        n_after: int,
        drift_type: str = "mean_shift",
        drift_intensity: float = 3.0,
    ) -> tuple[torch.Tensor, int]:
        if n_before < 1:
            raise ValueError(f"n_before must be >= 1, got {n_before}")
        if n_after < 0:
            raise ValueError(f"n_after must be >= 0, got {n_after}")
        if drift_type not in _VALID_DRIFT_TYPES:
            raise ValueError(
                f"drift_type must be one of {sorted(_VALID_DRIFT_TYPES)}, "
                f"got {drift_type!r}"
            )

        generator = torch.Generator().manual_seed(self.seed + 1)
        before = self._sample_gmm(
            n_before, self._means, self._stds, self._weights, generator
        )

        if n_after == 0:
            return before, n_before


        if drift_type == "mean_shift":
            shift_dir = torch.randn(self.d, generator=generator)
            shift_dir = shift_dir / shift_dir.norm().clamp_min(1e-12)
            new_means = self._means + shift_dir * drift_intensity
            new_stds = self._stds
            new_weights = self._weights
        elif drift_type == "variance_change":
            new_means = self._means
            new_stds = self._stds * drift_intensity
            new_weights = self._weights
        else:
            new_means = self._means
            new_stds = self._stds

            new_weights = self._weights.flip(0)

        after = self._sample_gmm(
            n_after, new_means, new_stds, new_weights, generator
        )
        stream = torch.cat([before, after], dim=0)
        return stream, n_before
