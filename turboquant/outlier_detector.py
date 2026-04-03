"""
Outlier channel detection for TurboQuant key compression.

Tracks per-layer channel RMS statistics over an initial calibration window and
freezes a boolean outlier mask once enough samples have been observed.
"""

from __future__ import annotations

import torch


class OutlierDetector:
    """
    Detect outlier channels during the first N tokens of prefill.

    Channels whose RMS exceeds ``threshold_multiplier * median_rms`` are marked
    as outliers and can bypass the standard rotation + quantization path.
    """

    def __init__(self, calibration_tokens: int = 128, threshold_multiplier: float = 10.0):
        if calibration_tokens <= 0:
            raise ValueError("calibration_tokens must be positive")
        if threshold_multiplier <= 0:
            raise ValueError("threshold_multiplier must be positive")

        self.calibration_tokens = calibration_tokens
        self.threshold_multiplier = threshold_multiplier
        self._sum_squares: dict[int, torch.Tensor] = {}
        self._counts: dict[int, int] = {}
        self._frozen_masks: dict[int, torch.Tensor] = {}

    def update(self, layer_idx: int, kv_tensor: torch.Tensor):
        """Feed KV tensors shaped (..., head_dim) during prefill calibration."""
        if layer_idx in self._frozen_masks:
            return
        if kv_tensor.numel() == 0:
            return

        flat = kv_tensor.reshape(-1, kv_tensor.shape[-1]).float()
        remaining = self.calibration_tokens - self._counts.get(layer_idx, 0)
        if remaining <= 0:
            self._freeze(layer_idx)
            return

        flat = flat[:remaining]
        sum_squares = (flat * flat).sum(dim=0)

        if layer_idx in self._sum_squares:
            self._sum_squares[layer_idx] = self._sum_squares[layer_idx] + sum_squares
        else:
            self._sum_squares[layer_idx] = sum_squares

        self._counts[layer_idx] = self._counts.get(layer_idx, 0) + flat.shape[0]
        if self._counts[layer_idx] >= self.calibration_tokens:
            self._freeze(layer_idx)

    def get_outlier_mask(self, layer_idx: int) -> torch.Tensor:
        """Return a boolean mask [head_dim] for the given layer."""
        if layer_idx in self._frozen_masks:
            return self._frozen_masks[layer_idx]

        if layer_idx not in self._sum_squares or self._counts.get(layer_idx, 0) == 0:
            raise KeyError(f"No calibration data available for layer {layer_idx}")

        return self._compute_mask(layer_idx)

    def is_frozen(self, layer_idx: int) -> bool:
        return layer_idx in self._frozen_masks

    def _compute_mask(self, layer_idx: int) -> torch.Tensor:
        count = max(self._counts.get(layer_idx, 0), 1)
        rms = torch.sqrt(self._sum_squares[layer_idx] / count)
        median_rms = rms.median()
        threshold = median_rms * self.threshold_multiplier
        return rms > threshold

    def _freeze(self, layer_idx: int):
        if layer_idx in self._frozen_masks:
            return
        self._frozen_masks[layer_idx] = self._compute_mask(layer_idx)
