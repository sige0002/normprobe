"""Compare public OpenPI assets and check the pinned numerical transforms.

The optional --upstream check runs only selected function bodies from pinned
hash-verified OpenPI Python sources, without loading JAX, a model or video.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import requests

from normprobe import PRESETS, Hub, Local, inspect_assets

PINS = json.loads(Path(__file__).with_name("inspection-pins.json").read_text())


def pinned(path, record):
    if not path.exists():
        data = requests.get(record["url"], timeout=60)
        data.raise_for_status()
        if hashlib.sha256(data.content).hexdigest() != record["sha256"]:
            raise ValueError(f"Different content for {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data.content)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"Different content for {path}")
    return raw


def upstream_functions(root):
    api = {}
    for name, record in PINS["official"].items():
        functions = []
        src = pinned(root / "official" / name, record)
        tree = ast.parse(src)
        for node in tree.body:
            if name == "transforms.py":
                if isinstance(node, ast.ClassDef) and node.name == "Normalize":
                    functions.extend(
                        f
                        for f in node.body
                        if isinstance(f, ast.FunctionDef)
                        and f.name in {"_normalize", "_normalize_quantile"}
                    )
            elif isinstance(node, ast.FunctionDef) and node.name in {
                "_decode_state",
                "_encode_actions_inv",
                "_joint_flip_mask",
                "_gripper_to_angular",
                "_normalize",
                "_unnormalize",
                "_gripper_from_angular_inv",
            }:
                functions.append(node)
        # Keep upstream helper globals separate. Only the functions above
        # from the exact reviewed source files can run, behind --upstream.
        namespace = {"np": np}
        code = compile(ast.Module(body=functions, type_ignores=[]), name, "exec")
        exec(code, namespace)  # noqa: S102 - opt-in trusted reference, pinned in inspection-pins.json
        api.update(
            {
                k: namespace[k]
                for k in (
                    ("_normalize", "_normalize_quantile")
                    if name == "transforms.py"
                    else ("_decode_state", "_encode_actions_inv")
                )
            }
        )
    return api


def check_sim(root, assets, reports):
    api = upstream_functions(root)
    paths = sorted((root / "sim/data").rglob("*.parquet"))
    table = pq.read_table(
        paths, columns=["observation.state", "action", "episode_index", "frame_index"]
    )
    state = np.array(table["observation.state"].to_pylist(), dtype=np.float32)
    act = np.array(table["action"].to_pylist(), dtype=np.float32)
    episode = table["episode_index"].to_numpy()
    frames = table["frame_index"].to_numpy()
    assert np.array_equal(episode, np.repeat(np.arange(50), 400))
    assert np.array_equal(frames, np.tile(np.arange(400), 50))
    x = np.array([api["_decode_state"](row, adapt_to_pi=True) for row in state])
    actions = api["_encode_actions_inv"](act, adapt_to_pi=True)
    assert x.dtype == actions.dtype == np.float64
    # Explicit 50 frames per anchor, clamped separately within each of 50 trials.
    source = episode[:, None] * 400 + np.minimum(frames[:, None] + np.arange(50), 399)
    y = actions[source]
    for report in reports:
        quant = report["normalization"] == "quantile"
        method = api["_normalize_quantile" if quant else "_normalize"]
        for name, pair in report["assets"].items():
            for key, vectors in [("state", x), ("actions", y)]:
                stats = SimpleNamespace(
                    **{k: np.array(v) for k, v in assets[name]["norm_stats"][key].items()}
                )
                scaled = method(None, vectors, stats)
                mask = np.abs(scaled) > (1 if quant else 3)
                entry = pair[key]
                counts = mask.reshape(len(x), -1, 14).sum(axis=(0, 2))
                assert counts.tolist() == entry["beyond_by_offset"]
                assert mask.size == entry["scalars"]
                for axis, report_axis in enumerate(entry["axes"]):
                    column = scaled[..., axis]
                    maximum = np.unravel_index(np.abs(column).argmax(), column.shape)
                    peak = report_axis["peak"]
                    assert peak["anchor"] == int(maximum[0])
                    assert peak["offset"] == (int(maximum[1]) if key == "actions" else 0)
                    assert peak["normalized"] == float(column[maximum])
                    assert report_axis["beyond"] == int(mask[..., axis].sum())
                print(name, report["normalization"], key, "exact counts and extrema", mask.size)


def main():
    if not __debug__:
        raise RuntimeError("Verification needs assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--upstream", action="store_true", help="run pinned Python functions")
    parser.add_argument(
        "--hub",
        action="store_true",
        help="also request the real arm and LIBERO numeric columns",
    )
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    root = args.cache
    assets = {
        k: json.loads(pinned(root / "assets" / (k + ".json"), v))
        for k, v in PINS["assets"].items()
    }
    for path, record in PINS["sim"].items():
        pinned(root / "sim" / path, record)

    def compare(group, src, profile, names, **kwargs):
        report = inspect_assets(src, PRESETS[profile], {k: assets[k] for k in names}, **kwargs)
        (args.out / (group + ".json")).write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        for name, pair in report["assets"].items():
            a = pair["actions"]
            print(group, name, a["beyond"], a["scalars"], flush=True)
        return report

    real = "pi0_aloha_pen_uncap"
    sim = "pi0_aloha_sim"
    pairs = [sim, real]
    report = compare("simulation", Local(root / "sim"), sim, pairs)
    # Exercise quantile arithmetic separately. The pi0 profile uses z-scores in practice.
    test = compare(
        "quantile-control", Local(root / "sim"), sim, [sim], normalization="quantile"
    )
    if args.upstream:
        check_sim(root, assets, [report, test])
    if args.hub:

        def pen():
            return Hub(
                "physical-intelligence/aloha_pen_uncap_diverse",
                "e82d8b40b8ac66c0b40273dd80a077dfc40b732e",
                budget=32 * 1024**2,
            )

        compare("pen", pen(), real, [real, sim])
        compare("pen05", pen(), "pi05_aloha_pen_uncap", ["pi05_base"])
        libero = Hub(
            "physical-intelligence/libero",
            "a4336d589d589045d1c56423ffdf3b88a0e19b1f",
            budget=32 * 1024**2,
        )
        compare("libero05", libero, "pi05_libero", ["pi05_libero", "pi0_libero"], first_files=6)


if __name__ == "__main__":
    main()
