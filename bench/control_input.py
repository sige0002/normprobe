"""Independent two-column input path for the v2.1 ALOHA sim fixture, see NOTICE."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_aloha(root: Path):
    paths = sorted((root / "data").rglob("*.parquet"))
    if len(paths) != 50:
        raise ValueError("Expected the 50-episode v2.1 simulation fixture")
    data = pq.read_table(paths, columns=["observation.state", "action"], use_threads=False)

    def arm(key):
        raw = data[key].combine_chunks().flatten().to_numpy().reshape(20000, 14)
        # The same left/right sign convention on each arm.
        return raw * np.array([1, -1, -1, 1, 1, 1, 1] * 2, dtype=np.float64)

    x, y = arm("observation.state"), arm("action")
    grip = [6, 13]
    length = 0.01844 + (0.058 - 0.01844) * x[:, grip]
    cosine = (0.022**2 + length**2 - 0.036**2) / (2 * 0.022 * length)
    x[:, grip] = (np.arcsin(cosine.clip(-1, 1)) - 0.5476) / (1.6296 - 0.5476)
    y[:, grip] = y[:, grip] * (1.491 + 0.6213) - 0.6213 - 0.5476
    return x.astype(np.float32), y.astype(np.float32)
