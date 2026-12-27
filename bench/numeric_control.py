"""An intentionally narrow baseline for pi0_aloha_sim using OpenPI's RunningStats.

No NormProbe imports. Assumes the known layout, order and widths of the
fixed v2.1 fixture. The ALOHA conversion follows OpenPI (see NOTICE).
"""

from pathlib import Path

import numpy as np
from control_input import load_aloha
from openpi.shared import normalize


def compute(root: Path, destination: Path):
    x, y = load_aloha(root)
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
