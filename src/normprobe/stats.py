"""OpenPI-compatible ordered accumulation and independent coverage diagnostics.

The estimator implements the OpenPI RunningStats conventions (Apache 2.0,
see NOTICE). Track loss of histogram mass explicitly, including constant axes.
"""

import numpy as np

BINS = 5000


def _bin_counts(column, edges):
    """All observations are in bounds. Include the rightmost endpoint."""
    lo, hi = edges[0], edges[-1]
    if edges.dtype != np.float64 or len(column) < 256 or hi - lo <= abs(lo) * 1e-8:
        cells = edges.searchsorted(column, side="right") - 1
        np.minimum(cells, BINS - 1, out=cells)
    else:
        # Grid extrema are derived from float32. For a nonconstant axis the
        # float64 grid resolves the entire span. Correct rounding at bin edges
        # against the actual linspace values, as in NumPy's uniform histogram.
        cells = ((column.astype(np.float64) - lo) * (BINS / (hi - lo))).astype(np.intp)
        np.minimum(cells, BINS - 1, out=cells)
        cells -= column < edges[cells]
        cells += (column >= edges[cells + 1]) & (cells < BINS - 1)
    return np.bincount(cells, minlength=BINS)


class Stats:
    def __init__(self, estimator="openpi"):
        if estimator not in ("openpi", "openpi-native", "keep-counts"):
            raise ValueError("Unknown estimator")
        self.keep_counts = estimator == "keep-counts"
        self.native = estimator == "openpi-native"
        self.count = 0

    def update(self, values):
        x = values.reshape(-1, values.shape[-1])
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected finite float32 vectors after transforms")
        low = x.min(axis=0)
        high = x.max(axis=0)
        mean = x.mean(axis=0)
        square = np.square(x).mean(axis=0)
        if not self.count:
            self.low, self.high = low, high
            self.mean, self.square = mean, square
            self.hist = np.zeros((x.shape[1], BINS), dtype=np.float64)
            self._grid(1e-10)
        else:
            if (low < self.low).any() or (high > self.high).any():
                self.low = np.minimum(self.low, low)
                self.high = np.maximum(self.high, high)
                self._grid(0)
            weight = len(x) / (self.count + len(x))
            self.mean += (mean - self.mean) * weight
            self.square += (square - self.square) * weight
        for column, edges, hist in zip(x.T, self.edges, self.hist, strict=True):
            hist += _bin_counts(column, edges)
        self.count += len(x)

    def _grid(self, pad):
        # Explicit float64 bounds also preserve NumPy 1.26 promotion on NumPy 2.
        bins = []
        for lo, hi in zip(self.low, self.high, strict=True):
            if not self.native:
                lo, hi = float(lo), float(hi)
            # Upstream pads the initial edges only. Subtracting even a
            # Python zero changes scalar promotion on some NumPy versions.
            if pad:
                lo, hi = lo - pad, hi + pad
            bins.append(np.linspace(lo, hi, BINS + 1))
        if self.count:
            for old, new, hist in zip(self.edges, bins, self.hist, strict=True):
                # OpenPI PR 1100 clips old bin edges into the new support.
                locations = np.clip(old[:-1], new[0], new[-1]) if self.keep_counts else old[:-1]
                hist[:] = np.histogram(locations, bins=new, weights=hist)[0]
        self.edges = bins

    def finish(self):
        if self.count < 2:
            raise ValueError("Need at least two usable observations")
        std = np.sqrt(np.maximum(self.square - self.mean**2, 0))
        cdf = self.hist.cumsum(axis=1)
        q01, q99 = np.array(
            [
                edges[c.searchsorted(np.array([0.01, 0.99]) * self.count)]
                for edges, c in zip(self.edges, cdf, strict=True)
            ]
        ).T
        out = {
            "mean": self.mean.tolist(),
            "std": std.tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
        }
        issues = {
            "vectors": self.count,
            "missing_histogram_counts": (self.count - cdf[:, -1]).astype(int).tolist(),
            "constant_axes": np.flatnonzero(self.low == self.high).tolist(),
            "zero_std_despite_variation": np.flatnonzero(
                (std == 0) & (self.low < self.high)
            ).tolist(),
            "collapsed_quantile_axes": np.flatnonzero(q01 >= q99).tolist(),
        }
        return out, issues
