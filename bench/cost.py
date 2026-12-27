"""Compare peak RSS, time and output semantics on Linux, without timing validation."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROFILE = "pi0_aloha_sim"
METHODS = ("control", "normprobe", "audit", "direct")


def direct(root, output):
    """Axis-at-a-time baseline for a new asset, without streaming compatibility."""
    import numpy as np
    from control_input import load_aloha

    x, y = load_aloha(root)
    anchors = np.arange(20000)[:, None]
    rows = np.minimum(anchors + np.arange(50), (anchors // 400 + 1) * 400 - 1)
    stats = {}
    for k, a in (("state", x), ("actions", y)):
        result = {"mean": [], "std": [], "q01": [], "q99": []}
        for col in a.T:
            # Avoid materializing multiple dense matrices. Partition one
            # contiguous vector after computing its moments in double precision.
            v = col.copy() if k == "state" else col[rows].ravel()
            result["mean"].append(float(v.mean(dtype=np.float64)))
            result["std"].append(float(v.std(dtype=np.float64)))
            q01, q99 = np.quantile(v, [0.01, 0.99], method="linear", overwrite_input=True)
            result["q01"].append(float(q01))
            result["q99"].append(float(q99))
        stats[k] = result
    output.write_text(json.dumps({"norm_stats": stats}, allow_nan=False))


def run_one(method, root, output):
    import resource

    if method == "direct":
        direct(root, output)
    elif method == "control":
        from numeric_control import compute

        compute(root, output.parent)
    else:
        from normprobe.cli import main

        args = [str(root), "--profile", PROFILE, "-o", str(output)]
        if method == "audit":
            args += ["--audit-quantiles", "--report", str(output.with_name("audit.json"))]
        if main(args):
            raise RuntimeError("NormProbe failed")
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def fields(stats, keys):
    return [n for name in ("state", "actions") for k in keys for n in stats[name][k]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--child", choices=METHODS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or args.rounds < 1:
        parser.error("Choose a positive number of rounds on Linux")
    if args.child:
        return run_one(args.child, args.root, args.output)
    expected = json.loads((HERE / "expected" / f"{PROFILE}.json").read_text())["norm_stats"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["round", "method", "process_s", "peak_rss_kib", "exact_112", "over_1e-6", "max_error"]
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE.parent / "src"), env.get("PYTHONPATH", "")])
    # A warm-up followed by a balanced Latin square. In each block of four
    # rounds every method occurs once in each position and follows every peer.
    for i in range(-1, args.rounds):
        results = []
        for offset in (0, 1, 3, 2):
            method = METHODS[(offset + i) % 4]
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "norm_stats.json"
                command = [
                    sys.executable,
                    __file__,
                    args.root,
                    "--child",
                    method,
                    "--output",
                    out,
                ]
                start = time.perf_counter()
                output = subprocess.check_output(command, env=env, text=True)
                elapsed = time.perf_counter() - start
                peak = int(output.splitlines()[-1])
                stats = json.loads(out.read_text())["norm_stats"]
                if method != "direct" and stats != expected:
                    raise ValueError(f"{method} diverged from OpenPI")
                if method == "audit":
                    audit = json.loads((out.parent / "audit.json").read_text())
                    empirical = [
                        value
                        for key in ("state", "actions")
                        for field in ("q01", "q99")
                        for value in audit[key]["quantile_audit"][field]["empirical"]
                    ]
                if method == "direct":
                    reference = fields(stats, ("q01", "q99"))
                keys = ("mean", "std", "q01", "q99")
                errors = [
                    abs(x - y)
                    for x, y in zip(fields(stats, keys), fields(expected, keys), strict=True)
                ]
                results.append(
                    [
                        i + 1,
                        method,
                        round(elapsed, 6),
                        peak,
                        errors.count(0),
                        sum(e > 1e-6 for e in errors),
                        max(errors),
                    ]
                )
        if len(empirical) != 56 or empirical != reference:
            raise ValueError("Audited quantiles differ from direct calculation")
        if i >= 0:
            writer.writerows(results)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
