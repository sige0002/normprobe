"""Check OpenPI PR 1026 and NormProbe on the same pre-normalization ALOHA arrays.

Only the PR's report code runs. No config resolution, loader, sampling or timing.
The two prefix controls remove known zero padding from in-memory asset copies.
"""

import argparse
import ast
import csv
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from inspect_assets import PINS, pinned, upstream_functions

from normprobe import PRESETS, Local, inspect_assets
from normprobe.reader import Rows, batches

PR = {
    "url": (
        "https://raw.githubusercontent.com/Physical-Intelligence/openpi/"
        "1bcc9fc33eb36dc09356610e87be7a4c33dd00e8/src/openpi/training/norm_stats_report.py"
    ),
    "sha256": "244051337d7db630cab17bb28aa91e91a91a809704f9c6fbeddfc46a5f54c35b",
}
SIM = "pi0_aloha_sim"
PEN = "pi0_aloha_pen_uncap"


def pr_functions(cache):
    source = pinned(cache / "upstream/norm_stats_report.py", PR)
    names = {"NormStatsReport", "analyze_norm_stats", "format_norm_stats_report"}
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    # Supply only the fields consumed by the PR. NormStats is a type annotation.
    scope = {"np": np, "dataclasses": dataclasses, "NormStats": SimpleNamespace}
    code = compile(ast.Module(nodes, []), "norm_stats_report.py", "exec")
    exec(code, scope)  # noqa: S102 - opt-in, hash-pinned reference
    return scope["analyze_norm_stats"], scope["format_norm_stats_report"]


def shared_inputs(cache):
    for path, record in PINS["sim"].items():
        pinned(cache / "sim" / path, record)
    api = upstream_functions(cache)
    paths = sorted((cache / "sim/data").rglob("*.parquet"))
    table = pq.read_table(paths, columns=["observation.state", "action"])
    x, y = (c.combine_chunks().flatten().to_numpy().reshape(20000, 14) for c in table.columns)
    state = np.stack([api["_decode_state"](row, adapt_to_pi=True) for row in x])
    actions = api["_encode_actions_inv"](y, adapt_to_pi=True)
    anchors = np.arange(20000)[:, None]
    source = np.minimum(anchors + np.arange(50), (anchors // 400 + 1) * 400 - 1)
    windows = actions[source]
    # Independently reconstruct 50 episodes of 400 rows and verify the exact
    # array passed to each NormProbe evaluation, including terminal repetitions.
    profile = PRESETS[SIM]
    rows = Rows(Local(cache / "sim"), profile)
    start = padded = 0
    for s, a, n in batches(rows, profile, for_inspection=True):
        stop = start + len(s)
        np.testing.assert_array_equal(s, state[start:stop], strict=True)
        np.testing.assert_array_equal(a, windows[start:stop], strict=True)
        start = stop
        padded += n
    assert start == 20000 and padded == 61250
    return {"state": state, "actions": windows}


def prefix(doc):
    """Retain the 14 active axes in a copy, including null quantile fields."""
    result = {}
    for key, params in doc["norm_stats"].items():
        result[key] = {}
        for field, v in params.items():
            if v is not None:
                assert len(v) == 32 and not any(v[14:])
            result[key][field] = v[:14] if v is not None else None
    return {"norm_stats": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--upstream", action="store_true", help="run pinned reference code")
    args = parser.parse_args()
    if not args.upstream or not __debug__:
        parser.error("Use --upstream and enable Python assertions")
    cache = args.cache
    analyze, render = pr_functions(cache)
    arrays = shared_inputs(cache)
    assets = {
        name: json.loads(pinned(cache / f"assets/{name}.json", PINS["assets"][name]))
        for name in (SIM, PEN, "pi05_base")
    }
    for name in (SIM, PEN):
        assets[name + "_prefix14"] = prefix(assets[name])
    report = inspect_assets(Local(cache / "sim"), PRESETS[SIM], assets)
    csv_out = csv.writer(sys.stdout, lineterminator="\n")
    csv_out.writerow(
        [
            "asset",
            "key",
            "data_width",
            "stats_width",
            "scalars",
            "pr_result",
            "pr_outside_fraction",
            "normprobe_outside_count",
            "normprobe_abs_z_gt_3",
        ]
    )
    for name, doc in assets.items():
        for key, values in arrays.items():
            stats = SimpleNamespace(
                **{
                    field: np.asarray(v) if v is not None else None
                    for field, v in doc["norm_stats"][key].items()
                }
            )
            result = analyze(key, values, stats)
            entry = report["assets"][name][key]
            assert result.num_values == entry["scalars"] and result.nonfinite_values == 0
            assert (result.data_dim, result.stats_dim) == (
                entry["width"],
                entry["stored_width"],
            )
            frac = result.outside_quantile_fraction
            count = entry["outside_quantiles"]
            if result.dimensions_match and count is not None:
                assert frac == count / result.num_values
            else:
                assert frac is None
            if name.endswith("_prefix14"):
                original = report["assets"][name.removesuffix("_prefix14")][key]
                assert (count, entry["beyond"]) == (
                    original["outside_quantiles"],
                    original["beyond"],
                )
            csv_out.writerow(
                [
                    name,
                    key,
                    result.data_dim,
                    result.stats_dim,
                    result.num_values,
                    render(result).split()[-1],
                    frac,
                    count,
                    entry["beyond"],
                ]
            )


if __name__ == "__main__":
    main()
