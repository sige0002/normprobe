"""An intentionally narrow baseline for pi0_aloha_sim using OpenPI's RunningStats.

No NormProbe imports. Assumes the known layout, order and widths of the
fixed v2.1 fixture. The ALOHA conversion follows OpenPI (see NOTICE).
"""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize


def compute(root: Path, destination: Path):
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
    x, y = x.astype(np.float32), y.astype(np.float32)
    state = normalize.RunningStats()
    action = normalize.RunningStats()
    for offset in range(0, 20000, 32):
        anchors = offset + np.arange(32)[:, None]
        rows = np.minimum(anchors + np.arange(50), (anchors // 400 + 1) * 400 - 1)
        state.update(x[offset : offset + 32])
        action.update(y[rows])
    normalize.save(
        destination, {"state": state.get_statistics(), "actions": action.get_statistics()}
    )
