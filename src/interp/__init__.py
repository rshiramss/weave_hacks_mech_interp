"""Mechanistic interpretability interventions for tool-choice routing."""

from src.interp.hooks import (
    residual_ablate_hook,
    residual_patch_hook,
    residual_steer_hook,
    residual_zero_ablate_hook,
    residual_mean_ablate_hook,
)

__all__ = [
    "residual_ablate_hook",
    "residual_patch_hook",
    "residual_steer_hook",
    "residual_zero_ablate_hook",
    "residual_mean_ablate_hook",
]
