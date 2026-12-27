"""Input transforms up to and including OpenPI's DeltaActions.

The vectorized ALOHA transforms follow the convention in openpi (Apache 2.0,
see NOTICE). Arithmetic stays in float64 until the simulated JAX hand-off.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

ARM_JOINTS = (*range(6), *range(7, 13))


@dataclass(frozen=True)
class Profile:
    name: str
    horizon: int
    batch_size: int
    delta: tuple[int, ...] = ()
    aloha: bool = False
    state: str = "observation.state"
    action: str = "action"
    widths: tuple[int, int] | None = None

    def __post_init__(self):
        if not all(type(x) is int and x > 0 for x in (self.horizon, self.batch_size)):
            raise ValueError("Expected positive integer horizon and batch size")
        if not self.state or not self.action or len(set(self.columns)) != len(self.columns):
            raise ValueError("Use distinct state, action and index column names")
        if len(set(self.delta)) != len(self.delta) or any(
            type(x) is not int or x < 0 for x in self.delta
        ):
            raise ValueError("Delta axes must be distinct nonnegative integers")

    @property
    def columns(self):
        return [self.state, self.action, "index", "episode_index", "frame_index", "timestamp"]

    def validate(self, ns, na):
        if self.widths and (ns, na) != self.widths:
            raise ValueError(
                f"{self.name} requires state/action widths {self.widths}, got {(ns, na)}"
            )
        if self.aloha and (ns, na) != (14, 14):
            raise ValueError("ALOHA adaptation requires 14 state and 14 action coordinates")
        if any(i >= min(ns, na) for i in self.delta):
            raise ValueError("Delta axes must exist in both state and action vectors")

    def inputs(self, state, actions):
        """Apply the training transforms before normalization and batch collation."""
        self.validate(state.shape[-1], actions.shape[-1])
        if self.aloha:
            state, actions = _adapt(state, actions)
        elif self.delta:
            actions = actions.copy()
        if self.delta:
            axes = list(self.delta)
            actions[:, :, axes] -= state[:, None, axes]
        return state, actions

    def transform(self, state, actions):
        """Return the float32 batch consumed by the statistics generator."""
        state, actions = self.inputs(state, actions)
        return (
            np.ascontiguousarray(state, dtype=np.float32),
            np.ascontiguousarray(actions, dtype=np.float32),
        )


def _adapt(state, actions):
    # Convert measured linear openings and commanded angular openings separately.
    flip = np.ones(14, dtype=np.float64)
    flip[[1, 2, 8, 9]] = -1
    grips = [6, 13]
    state = state * flip
    actions = actions * flip
    length = state[:, grips] * (0.05800 - 0.01844) + 0.01844
    cosine = (0.022**2 + length**2 - 0.036**2) / (2 * 0.022 * length)
    angle = np.arcsin(np.clip(cosine, -1.0, 1.0))
    state[:, grips] = (angle - 0.5476) / (1.6296 - 0.5476)
    actions[:, :, grips] = actions[:, :, grips] * (1.4910 - (-0.6213)) + (-0.6213) - 0.5476
    return state, actions


_LIBERO = Profile("pi0_libero", 50, 32, tuple(range(6)), False, "state", "actions", (8, 7))
_ALOHA = Profile("pi0_aloha_pen_uncap", 50, 32, ARM_JOINTS, True, widths=(14, 14))
PRESETS = {
    p.name: p
    for p in (
        _LIBERO,
        replace(_LIBERO, name="pi05_libero", horizon=10, batch_size=256, delta=()),
        _ALOHA,
        replace(_ALOHA, name="pi05_aloha_pen_uncap", batch_size=64),
        replace(_ALOHA, name="pi0_aloha_sim", delta=()),
    )
}
