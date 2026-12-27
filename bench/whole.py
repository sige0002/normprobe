"""Recompute all ALOHA pen stats with official OpenPI routines on projected rows.

Requires the reference environment. No training, model inference or image decoding.
Pass --replay DIR to reuse a local projection containing the original numerical data.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from openpi import transforms
from openpi.policies.aloha_policy import AlohaInputs
from openpi.shared import normalize

from normprobe import PRESETS, Hub, Local, calculate, differences

REPO = "physical-intelligence/aloha_pen_uncap_diverse"
REV = "e82d8b40b8ac66c0b40273dd80a077dfc40b732e"


class Record(Hub):
    def __init__(self, directory):
        self.destination = directory
        super().__init__(REPO, REV)

    def read(self, name, columns):
        table = super().read(name, columns)
        dst = self.destination / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        pq.write_table(table, dst)
        return table


def reference(root):
    # This independent traversal uses the known 300-frame episode layout.
    # The single dummy camera is required by the real image packer.
    convert = AlohaInputs(adapt_to_pi=True)
    delta = transforms.DeltaActions(transforms.make_bool_mask(6, -1, 6, -1))
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    image = np.zeros((3, 1, 1), np.uint8)
    batch = []
    files = sorted((root / "data").rglob("*.parquet"))
    assert len(files) == 123
    for episode, file in enumerate(files):
        df = pq.ParquetFile(file).read(columns=["episode_index", "observation.state", "action"])
        assert len(df) == 300 and set(df["episode_index"].to_pylist()) == {episode}
        x = np.array(df["observation.state"].to_pylist(), np.float32)
        y = np.array(df["action"].to_pylist(), np.float32)
        for t in range(300):
            indices = [min(j, 299) for j in range(t, t + 50)]
            row = convert({"state": x[t], "actions": y[indices], "images": {"cam_high": image}})
            batch.append(delta(row))
            if len(batch) == 32:
                for key, running in stats.items():
                    running.update(np.stack([s[key] for s in batch]).astype(np.float32))
                batch.clear()
    assert len(batch) == 4
    return json.loads(
        normalize.serialize_json({k: v.get_statistics() for k, v in stats.items()})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        root = args.replay or Path(name)
        source = Local(root) if args.replay else Record(root)
        got, report = calculate(source, PRESETS["pi0_aloha_pen_uncap"], workers=5)
        normalized = reference(root)
        errors = differences(got, normalized, atol=0)
        print(
            json.dumps(
                {"read": report["read"], "frames": report["frames"], "mismatches": errors},
                indent=2,
            )
        )
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
