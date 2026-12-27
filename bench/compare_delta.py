"""Time the numerical paths on identical unadapted vectors, including a delta mask.

Run with --upstream to download the pinned simulation and execute reviewed,
hash-verified numerical functions from OpenTau and OpenPI. No training loader,
image decoding, model or persistent statistics cache is involved.
"""

import argparse
import ast
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

TAU = (
    "https://raw.githubusercontent.com/TensorAuto/OpenTau/"
    "64544b98711534f14c1ba714672e0c490e589063/src/opentau/datasets/"
)
PINS = {
    "compute_stats.py": {
        "url": TAU + "compute_stats.py",
        "sha256": "663a5444f31d5d7f402754b93103a5149f047e7745f4c9a7d2db17972f316f20",
    },
    "delta_action_stats.py": {
        "url": TAU + "delta_action_stats.py",
        "sha256": "1e2b37851b096239c1ca12ffc0833e29149dc7313d8457f31415e38a92a78b6f",
    },
    "normalize.py": {
        "url": (
            "https://raw.githubusercontent.com/Physical-Intelligence/openpi/"
            "215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/normalize.py"
        ),
        "sha256": "6c2cea4946fb07e51801530400d2b2fd94730e195cd290d6b6960114eca9739d",
    },
}
METHODS = ("opentau_1", "opentau_3", "normprobe", "openpi")
COLS = ("observation.state", "action")
DELTA = (*range(6), *range(7, 13))
FIELDS = ("mean", "std", "q01", "q99")


def prepare(cache, directory):
    from inspect_assets import PINS as fixtures
    from inspect_assets import pinned

    for path, record in fixtures["sim"].items():
        pinned(cache / "sim" / path, record)
    paths = sorted((cache / "sim/data").rglob("*.parquet"))
    assert len(paths) == 3
    # Importable temporary modules also work for spawned worker processes.
    package = directory / "opentau/datasets"
    package.mkdir(parents=True)
    for folder in (package, package.parent):
        (folder / "__init__.py").touch()

    def stage(name, destination, imports, wanted):
        raw = pinned(cache / "upstream" / name, PINS[name])
        selected = []
        for node in ast.parse(raw).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted:
                selected.append(node)
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if isinstance(target, ast.Name) and target.id in wanted:
                    selected.append(node)
        assert len(selected) == len(wanted)
        destination.write_text(imports + "\n" + ast.unparse(ast.Module(selected, [])))

    # Replace the Pydantic result container. The RunningStats methods are unchanged.
    stage(
        "normalize.py",
        directory / "upstream_running.py",
        "import numpy as np\nfrom types import SimpleNamespace as NormStats",
        {"RunningStats"},
    )
    stage(
        "compute_stats.py",
        package / "compute_stats.py",
        "import logging, warnings\nimport numpy as np\nfrom typing import Optional",
        {
            "QUANTILE_STAT_NAMES",
            "_MAX_NAMED_CONTRIBUTORS",
            "_describe_contributors",
            "_warn_dropped_quantiles",
            "aggregate_feature_stats",
        },
    )
    stage(
        "delta_action_stats.py",
        package / "delta_action_stats.py",
        "import logging, os\nimport numpy as np\nfrom typing import Any\n"
        "from collections.abc import Sequence\nfrom concurrent.futures import ProcessPoolExecutor",
        {
            "RunningStats",
            "_gather_chunks",
            "_select_anchor_rows",
            "_parquet_selected_rows",
            "_allocate_row_budgets",
            "_process_parquet_file",
            "_merge_running",
            "compute_delta_action_stats",
        },
    )
    return paths


def columns(paths):
    import pyarrow.parquet as pq

    table = pq.read_table(paths, columns=list(COLS), use_threads=False)
    return [c.combine_chunks().flatten().to_numpy().reshape(20000, 14) for c in table.columns]


def control(paths, running):
    """Independent fixed-layout traversal using the pinned OpenPI estimator."""
    import numpy as np

    state, action = columns(paths)
    sx, ay = running(), running()
    for i in range(0, len(state), 32):
        anchors = np.arange(i, i + 32)[:, None]
        rows = np.minimum(anchors + np.arange(50), (anchors // 400 + 1) * 400 - 1)
        window = action[rows]
        window[:, :, DELTA] -= state[i : i + 32, None, DELTA]
        sx.update(state[i : i + 32])
        ay.update(window)
    return {"state": vars(sx.get_statistics()), "actions": vars(ay.get_statistics())}


def child(root, method, destination, native):
    import numpy as np
    import pyarrow.parquet  # noqa: F401 - same import boundary for every method

    if method == "openpi":
        from upstream_running import RunningStats
    elif method == "normprobe":
        from normprobe import Local, Profile, calculate
    else:
        from opentau.datasets.delta_action_stats import compute_delta_action_stats

    start = time.perf_counter()
    if method != "normprobe":
        paths = sorted((root / "data").rglob("*.parquet"))
    if method == "openpi":
        result = control(paths, RunningStats)
    elif method == "normprobe":
        doc, info = calculate(
            Local(root),
            Profile("custom", 50, 32, DELTA),
            estimator="openpi-native" if native else "openpi",
        )
        assert info["padded_actions"] == 61250 and info["actions"]["vectors"] == 1000000
        result = doc["norm_stats"]
    else:
        result = compute_delta_action_stats(
            parquet_paths=[str(p) for p in paths],
            state_col=COLS[0],
            action_col=COLS[1],
            state_index=None,
            action_index=None,
            delta_map={i: i for i in DELTA},
            chunk_offsets=range(50),
            strategy="nearest",
            episodes=None,
            max_workers=int(method[-1]),
        )
        assert result["state"]["count"][0] == 20000
        assert result["actions"]["count"][0] == 1000000
    common = {
        k: {f: np.asarray(result[k][f]).tolist() for f in FIELDS} for k in ("state", "actions")
    }
    with destination.open("x") as out:
        json.dump(common, out, allow_nan=False)
    print(time.perf_counter() - start)


def empirical(paths):
    """Exact linear quantiles using the same physical rows and float64 subtraction."""
    import numpy as np
    import pyarrow.parquet as pq

    meta = pq.read_table(paths, columns=["episode_index", "frame_index"])
    np.testing.assert_array_equal(
        meta["episode_index"].to_numpy(), np.repeat(np.arange(50), 400)
    )
    np.testing.assert_array_equal(meta["frame_index"].to_numpy(), np.tile(np.arange(400), 50))
    # These shards all end at episode boundaries.
    assert [pq.ParquetFile(p).metadata.num_rows for p in paths] == [9200, 9200, 1600]
    state, action = [c.astype(np.float64) for c in columns(paths)]
    frame = np.arange(400)[:, None]
    rows = (
        400 * np.arange(50)[:, None, None] + np.minimum(frame + np.arange(50), 399)
    ).reshape(20000, 50)
    q = [np.quantile(state, [0.01, 0.99], axis=0)]
    per_axis = []
    for i in range(14):
        window = action[rows, i]
        if i in DELTA:
            window -= state[:, None, i]
        per_axis.append(np.quantile(window, [0.01, 0.99]))
    q.append(np.array(per_axis).T)
    return np.array(q).ravel()


def flat(stats, fields=FIELDS):
    import numpy as np

    return np.array([stats[k][f] for k in ("state", "actions") for f in fields]).ravel()


def trials(args, directory):
    import numpy as np

    if np.__version__ != "1.26.4":
        print(
            "The published baseline uses NumPy 1.26.4. OpenPI bin edges can change "
            "with NumPy versions. Compare the exact_112 column.",
            file=sys.stderr,
        )
    paths = prepare(args.cache, directory)
    quantiles = empirical(paths)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(directory),
            str(Path(__file__).resolve().parents[1] / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "round",
            "method",
            "process_s",
            "compute_s",
            "exact_112",
            "over_1e-6",
            "max_abs_vs_openpi",
            "max_abs_vs_empirical_q",
        ]
    )

    def run(cache, method):
        dst = directory / "output.json"
        command = [
            sys.executable,
            __file__,
            str(cache),
            "--upstream",
            "--child",
            method,
            "--output",
            str(dst),
        ]
        if args.native:
            command.append("--native")
        start = time.perf_counter()
        result = subprocess.check_output(command, env=env, text=True)
        elapsed = time.perf_counter() - start
        stats = json.loads(dst.read_text())
        dst.unlink()
        return stats, round(elapsed, 6), round(float(result), 6)

    outputs = {}

    def record(index, method, stats, wall="", computed=""):
        errors = np.abs(flat(stats) - flat(outputs["openpi"]))
        assert errors.size == 112
        quantile_errors = np.abs(flat(stats, ("q01", "q99")) - quantiles)
        writer.writerow(
            [
                index,
                method,
                wall,
                computed,
                int((errors == 0).sum()),
                int((errors > 1e-6).sum()),
                float(errors.max()),
                float(quantile_errors.max()),
            ]
        )
        sys.stdout.flush()

    # One unmeasured warm-up, then rotate a balanced Latin square.
    for i in range(-1, args.rounds):
        for slot in (0, 1, 3, 2):
            method = METHODS[(slot + i) % 4]
            stats, wall, computed = run(args.cache, method)
            if i < 0:
                outputs[method] = stats
                continue
            assert outputs[method] == stats
            assert outputs["opentau_1"] == outputs["opentau_3"]
            record(i + 1, method, stats, wall, computed)
    # Remove only the file boundaries. A single part bypasses OpenTau's cross-file
    # aggregation. Exclude the repack and these diagnostic runs from timing.
    import pyarrow.parquet as pq

    merged = directory / "merged"
    (merged / "sim/data").mkdir(parents=True)
    (merged / "sim/meta").mkdir()
    (merged / "sim/meta/info.json").write_bytes(
        (args.cache / "sim/meta/info.json").read_bytes()
    )
    pq.write_table(pq.read_table(paths), merged / "sim/data/all.parquet")
    for method in ("opentau_1", "normprobe"):
        stats, _, _ = run(merged, method)
        if method == "normprobe":
            assert stats == outputs["normprobe"]
        record("", method + "_merged", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--native", action="store_true", help="Use the installed NumPy version's bin edges"
    )
    parser.add_argument(
        "--upstream", action="store_true", help="run pinned numerical functions"
    )
    parser.add_argument("--child", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.upstream or not __debug__ or args.rounds < 1:
        parser.error("Use --upstream, positive rounds and enabled assertions")
    if args.child:
        child(args.cache / "sim", args.child, args.output, args.native)
    else:
        with TemporaryDirectory() as tmp:
            trials(args, Path(tmp))


if __name__ == "__main__":
    main()
