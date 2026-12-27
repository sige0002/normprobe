"""Generate or check a statistics file. Do not edit the dataset or checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy
import pyarrow

from . import PRESETS, Hub, Local, Profile, calculate, differences


def _profile(a):
    options = {
        k: getattr(a, k)
        for k in ("horizon", "batch_size", "state", "action")
        if getattr(a, k) is not None
    }
    if a.delta is not None:
        options["delta"] = (
            () if a.delta == "none" else tuple(int(n) for n in a.delta.split(","))
        )
    if a.profile != "custom":
        return replace(PRESETS[a.profile], **options)
    if not {"horizon", "batch_size", "delta"} <= set(options):
        raise ValueError(
            "Custom profiles need --horizon, --batch-size and --delta (none or zero-based axes)"
        )
    return Profile("custom", **options)


def _write(path, doc):
    text = json.dumps(doc, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as out:
        out.write(text + "\n")


def _summary(r):
    p = r["profile"]
    print("Estimator", r["estimator"])
    print(
        f"{p['name']} · {r['frames']:,} frames · {r['episodes']:,} episodes · horizon {p['horizon']} · batch {p['batch_size']}"
    )
    if r["partial"]:
        print("PARTIAL result for the first", r["files"], "files only")
    if r["commit"]:
        info = r["read"]
        print(f"Hub commit {r['commit']}")
        print(
            f"Read {info['parquet_bytes']:,} of {info['source_bytes']:,} Parquet bytes · {info['bytes']:,} total payload bytes · {info['requests']} requests"
        )
    print(
        f"{r['state']['vectors']:,} anchors · {r['discarded_anchors']:,} excluded by drop_last · {r['padded_actions']:,} repeated terminal actions"
    )
    if missing := r["episodes_without_anchors"]:
        print(f"Warning · episodes with no training anchors · {missing}")
    for name in ("state", "actions"):
        if audit := r[name].get("quantile_audit"):
            for field in ("q01", "q99"):
                errors = audit[field]["absolute_error"]
                axis = int(numpy.argmax(errors))
                empirical = audit[field]["empirical"][axis]
                print(
                    f"{name} {field} · max absolute error {errors[axis]:.9g} "
                    f"on axis {axis} · empirical {empirical:.9g}"
                )
        counts = r[name]["missing_histogram_counts"]
        lost = [f"{i}={c}" for i, c in enumerate(counts) if c]
        if lost:
            print(f"Warning · {name} histogram lost counts by axis · {', '.join(lost)}")
        for key in ("constant_axes", "zero_std_despite_variation", "collapsed_quantile_axes"):
            if r[name][key]:
                print(f"Warning · {name} {key.replace('_', ' ')} {r[name][key]}")
    if "differences" in r:
        errors = r["differences"]
        if errors:
            print(f"{len(errors)} values differ by more than {r['atol']:g}")
            for e in sorted(errors, key=lambda e: -abs(e["file"] - e["computed"]))[:6]:
                print(f"  {e['field']} · computed {e['computed']:.10g} · file {e['file']:.10g}")
        else:
            print(f"All statistics match within absolute tolerance {r['atol']:g}")

    if "quantile_limit" in r:
        result = r["quantile_limit"]
        exceeded = result["exceeded"]
        print(f"Quantile limit {result['max_absolute_error']:g} · {len(exceeded)} violations")
        for item in sorted(exceeded, key=lambda e: -e["absolute_error"])[:6]:
            print(
                f"  {item['source']} {item['field']} · absolute error "
                f"{item['absolute_error']:.9g}"
            )


def _check_quantiles(report, limit, stored):
    # A loose --atol can admit a stored value with a larger empirical error.
    exceeded = []
    for group in ("state", "actions"):
        for name in ("q01", "q99"):
            audited = report[group]["quantile_audit"][name]
            for axis, empirical in enumerate(audited["empirical"]):
                errors = {"computed": audited["absolute_error"][axis]}
                if stored is not None:
                    value = stored["norm_stats"][group][name][axis]
                    errors["file"] = abs(value - empirical)
                for source, error in errors.items():
                    if error > limit:
                        exceeded.append(
                            {
                                "source": source,
                                "field": f"{group}.{name}[{axis}]",
                                "absolute_error": error,
                            }
                        )
    return {"max_absolute_error": limit, "exceeded": exceeded}


def _unique(pairs):
    out = {}
    for name, value in pairs:
        if name in out:
            raise ValueError(f"Repeated key {name}")
        out[name] = value
    return out


def _progress(done, total, frames):
    if done == total or done == 1 or done % max(1, total // 20) == 0:
        print(f"Read {done}/{total} files · {frames:,} frames", file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, prog="normprobe")
    parser.add_argument("source", help="Local LeRobot root or hf://owner/dataset")
    parser.add_argument(
        "--estimator",
        choices=("openpi", "keep-counts"),
        default="openpi",
        help="Reproduce OpenPI or keep histogram counts when bounds change",
    )
    parser.add_argument("--profile", choices=[*PRESETS, "custom"], required=True)
    parser.add_argument("--state", help="Parquet state column")
    parser.add_argument("--action", help="Parquet action column")
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--delta",
        help="none or comma-separated zero-based action axes to subtract the current state from",
    )
    parser.add_argument("--revision", help="Hub branch, tag or full SHA. Defaults to main")
    parser.add_argument(
        "--budget-mib",
        type=int,
        default=128,
        help="Hub response payload budget in MiB (128 by default)",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Concurrent Hub file reads (default 4)"
    )
    parser.add_argument(
        "--first-files",
        type=int,
        help="Limit to the first N episode files in v2, for debugging only",
    )
    parser.add_argument(
        "--audit-quantiles",
        action="store_true",
        help="Report error against empirical q01/q99 on exactly the consumed windows",
    )
    parser.add_argument(
        "--max-quantile-error",
        type=float,
        metavar="LIMIT",
        help="Audit q01/q99 and block output on absolute error above LIMIT, in axis units",
    )
    parser.add_argument(
        "--audit-mib",
        type=int,
        default=256,
        help="Limit retained float32 vectors during quantile audit (default 256 MiB)",
    )
    parser.add_argument("--check", type=Path, help="Existing OpenPI norm_stats.json to compare")
    parser.add_argument(
        "--atol", type=float, default=1e-6, help="Absolute tolerance for --check (default 1e-6)"
    )
    parser.add_argument(
        "--report", type=Path, help="Write diagnostics and mismatches to a new JSON file"
    )
    parser.add_argument("-o", "--output", type=Path, help="Write a NEW OpenPI norm_stats.json")
    a = parser.parse_args(argv)
    try:
        limit = a.max_quantile_error
        if limit is not None and (not numpy.isfinite(limit) or limit < 0):
            raise ValueError("--max-quantile-error must be finite and nonnegative")
        profile = _profile(a)
        if profile.horizon * profile.batch_size > 2_000_000:
            raise ValueError("Use at most two million action vectors per batch")
        if a.first_files is not None and a.output:
            raise ValueError("--first-files only supports diagnostics and --check")
        if a.output and a.report and a.report.resolve() == a.output.resolve():
            raise ValueError("Use distinct output and report paths")
        for path in (a.output, a.report):
            if path and (path.exists() or not path.parent.is_dir()):
                raise ValueError(f"Choose a new file in an existing directory for {path}")
        other = None
        if a.check:
            other = json.loads(a.check.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if a.source.startswith("hf://"):
            source = Hub(a.source[5:], a.revision or "main", budget=a.budget_mib * 1024**2)
        else:
            if a.revision is not None:
                raise ValueError("--revision requires hf://owner/dataset")
            source = Local(a.source)
        data, report = calculate(
            source,
            profile,
            first_files=a.first_files,
            workers=a.workers,
            estimator=a.estimator,
            audit_quantiles=a.audit_quantiles or limit is not None,
            audit_mib=a.audit_mib,
            progress=_progress if sys.stderr.isatty() else None,
        )
        report.update(numpy=numpy.__version__, pyarrow=pyarrow.__version__)
        if report["commit"]:
            report["repo"] = a.source
        if a.check:
            report.update(differences=differences(data, other, atol=a.atol), atol=a.atol)
        if limit is not None:
            report["quantile_limit"] = _check_quantiles(report, limit, other)
        _summary(report)
        if a.report:
            _write(a.report, report)
        if report.get("differences"):
            return 1
        if limit is not None and report["quantile_limit"]["exceeded"]:
            return 3
        if a.output:
            _write(a.output, data)
            print("Wrote", a.output)
        return 0
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        ArithmeticError,
        LookupError,
        pyarrow.ArrowException,
    ) as exc:
        print(f"normprobe: {exc}", file=sys.stderr)
        return 2
