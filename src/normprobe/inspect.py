"""Read-only inspection of actual transformed windows under one or more assets."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import asdict

import numpy as np

from .profiles import PRESETS
from .reader import Rows, batches

_EPSILON = 1e-6


def _fields(params, key, width, mode):
    if not isinstance(params, dict):
        raise TypeError(f"Missing norm_stats.{key}")
    if set(params) - {"mean", "std", "q01", "q99"}:
        raise ValueError(f"Unexpected fields in norm_stats.{key}")
    has_q = params.get("q01") is not None
    if has_q != (params.get("q99") is not None) or (mode == "quantile" and not has_q):
        raise ValueError(f"{key} needs both q01 and q99")
    arrays = {}
    keys = ["mean", "std"] + (["q01", "q99"] if has_q else [])
    for field in keys:
        v = params.get(field)
        name = f"{key}.{field}"
        if not isinstance(v, list) or not v or not all(type(n) in (int, float) for n in v):
            raise ValueError(f"Expected a numeric vector for {name}")
        x = np.array(v, dtype=np.float64)
        if not np.isfinite(x).all() or x.size < width:
            raise ValueError(f"Invalid {name} or fewer than {width} coordinates")
        if (x[width:] != 0).any():
            raise ValueError(
                f"{name} has nonzero values beyond axis {width - 1}. Check the robot and action space"
            )
        arrays[field] = x
    if len({len(a) for a in arrays.values()}) != 1:
        raise ValueError(f"Inconsistent statistics widths for {key}")
    if (arrays["std"] < 0).any() or (has_q and (arrays["q01"] > arrays["q99"]).any()):
        raise ValueError(f"Invalid standard deviation or quantile order for {key}")
    return len(arrays["mean"]), {k: x[:width] for k, x in arrays.items()}


class _WindowReport:
    def __init__(self, params, key, width, mode):
        self.width = width
        self.stored, self.fields = _fields(params, key, width, mode)
        self.mode = mode
        self.minimum = np.full(width, np.inf)
        self.maximum = np.full(width, -np.inf)
        self.outside = np.zeros(width, dtype=np.int64)
        self.beyond = np.zeros(width, dtype=np.int64)
        self.peak = np.full(width, -np.inf)
        self.example = [None] * width
        self.vectors = 0
        self.horizon_counts = None
        self.anchors = 0

    def update(self, values):
        x = values.reshape(-1, self.width).astype(np.float64, copy=False)
        horizon = x.shape[0] // len(values)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite data after profile transform")
        stats = self.fields
        self.minimum = np.minimum(self.minimum, x.min(axis=0))
        self.maximum = np.maximum(self.maximum, x.max(axis=0))
        if "q01" in stats:
            self.outside += ((x < stats["q01"]) | (x > stats["q99"])).sum(axis=0)
        if self.mode == "quantile":
            y = (x - stats["q01"]) / (stats["q99"] - stats["q01"] + _EPSILON) * 2.0 - 1.0
            mask = np.abs(y) > 1.0
        else:
            y = (x - stats["mean"]) / (stats["std"] + _EPSILON)
            mask = np.abs(y) > 3.0
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite normalized values")
        self.beyond += mask.sum(axis=0)
        if self.horizon_counts is None:
            self.horizon_counts = np.zeros(horizon, dtype=np.int64)
        self.horizon_counts += mask.reshape(len(values), horizon, self.width).sum(axis=(0, 2))
        ids = np.argmax(np.abs(y), axis=0)
        peaks = np.abs(y[ids, np.arange(self.width)])
        for axis in np.flatnonzero(peaks > self.peak):
            idx = int(ids[axis])
            self.example[axis] = {
                "anchor": self.anchors + idx // horizon,
                "offset": idx % horizon,
                "value": float(x[idx, axis]),
                "normalized": float(y[idx, axis]),
            }
        self.peak = np.maximum(peaks, self.peak)
        self.anchors += len(values)
        self.vectors += len(x)

    def finish(self, starts, total):
        fields = self.fields
        scale = fields["std"] if self.mode == "zscore" else fields["q99"] - fields["q01"]
        axes = []
        for i, example in enumerate(self.example):
            idx = example["anchor"]
            episode = bisect_right(starts, idx) - 1
            boundary = starts[episode + 1] if episode + 1 < len(starts) else total
            source = min(idx + example["offset"], boundary - 1)
            axes.append(
                {
                    "axis": i,
                    "observed_min": float(self.minimum[i]),
                    "observed_max": float(self.maximum[i]),
                    "beyond": int(self.beyond[i]),
                    "outside_quantiles": int(self.outside[i]) if "q01" in fields else None,
                    "peak": {
                        **example,
                        "episode_index": episode,
                        "frame_index": idx - starts[episode],
                        "source_frame_index": source - starts[episode],
                    },
                    "active_scale": float(scale[i]),
                }
            )
        return {
            "width": self.width,
            "stored_width": self.stored,
            "ignored_zero_axes": self.stored - self.width,
            "vectors": self.vectors,
            "scalars": self.vectors * self.width,
            "observed_span_le_epsilon": np.flatnonzero(
                self.maximum - self.minimum <= _EPSILON
            ).tolist(),
            "scale_le_epsilon": np.flatnonzero(scale <= _EPSILON).tolist(),
            "beyond": int(self.beyond.sum()),
            "beyond_by_offset": self.horizon_counts.tolist(),
            "outside_quantiles": int(self.outside.sum()) if "q01" in fields else None,
            "largest_peak_axis": int(self.peak.argmax()),
            "axes": axes,
        }


def inspect_assets(
    source, profile, assets, *, normalization=None, first_files=None, workers=4, progress=None
):
    """Inspect one or more named OpenPI documents without fitting replacement statistics."""
    if normalization is None:
        if profile.name not in PRESETS:
            raise ValueError("Custom profiles require --normalization zscore or quantile")
        normalization = "quantile" if profile.name.startswith("pi05_") else "zscore"
    if normalization not in {"zscore", "quantile"}:
        raise ValueError("Choose zscore or quantile")
    if not assets:
        raise ValueError("Provide at least one normalization asset")
    for name, doc in assets.items():
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("norm_stats"), dict)
            or set(doc["norm_stats"]) != {"state", "actions"}
        ):
            raise ValueError(f"{name} needs norm_stats.state and norm_stats.actions")
    rows = Rows(source, profile, first_files, workers, progress)
    starts = []

    def tracked():
        previous = -1
        offset = 0
        for e, x, y in rows:
            starts.extend((np.flatnonzero(np.diff(e, prepend=previous)) + offset).tolist())
            previous = int(e[-1])
            offset += len(e)
            yield e, x, y

    evaluators = {}
    anchors = padded = 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for x, y, n in batches(tracked(), profile, for_inspection=True):
            for name, doc in assets.items():
                if name not in evaluators:
                    try:
                        evaluators[name] = {
                            k: _WindowReport(
                                doc["norm_stats"][k], k, data.shape[-1], normalization
                            )
                            for k, data in (("state", x), ("actions", y))
                        }
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"{name}: {exc}") from exc
                evaluators[name]["state"].update(x)
                evaluators[name]["actions"].update(y)
            anchors += len(x)
            padded += n
    if not anchors:
        raise ValueError("No complete batch to inspect")
    return {
        "schema": "normprobe.inspect.v1",
        "profile": asdict(profile),
        "normalization": normalization,
        "epsilon": _EPSILON,
        "abs_threshold": 1 if normalization == "quantile" else 3,
        "frames": rows.total,
        "anchors": anchors,
        "padded_actions": padded,
        "episodes": rows.episodes,
        "discarded_anchors": rows.total - anchors,
        "episodes_without_anchors": list(range(rows.last_anchor_episode + 1, rows.episodes)),
        "files": len(rows.files),
        "partial": rows.partial,
        "read": source.report(),
        "commit": getattr(source, "sha", None),
        "assets": {
            name: {k: value.finish(starts, rows.total) for k, value in ea.items()}
            for name, ea in evaluators.items()
        },
    }
