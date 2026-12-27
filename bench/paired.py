"""Run alternating fresh-process trials, verifying every saved number before logging."""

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


def trial(name, root, output):
    if name == "control":
        from numeric_control import compute

        start = time.perf_counter()
        compute(root, output.parent)
    else:
        from normprobe.cli import main

        start = time.perf_counter()
        status = main([str(root), "--profile", PROFILE, "-o", str(output)])
        if status:
            raise RuntimeError(status)
    print(time.perf_counter() - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--previous-src", type=Path)
    p.add_argument("--child", choices=("control", "normprobe", "previous"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.child:
        trial(args.child, args.root, args.output)
        return

    expected = json.loads((HERE / "expected" / f"{PROFILE}.json").read_text())
    names = ["control", "normprobe"]
    if args.previous_src:
        names.append("previous")
    if not (os.environ.get("PYTHONPATH") and args.rounds > 0):
        p.error("Set PYTHONPATH to OpenPI's src directory and choose positive rounds")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "name", "process_s", "after_import_s", "equal_values"])
    for i in range(args.rounds + 1):
        # Rotate the first position, alternating direction in groups of N trials.
        order = names[(i % len(names)) :] + names[: (i % len(names))]
        if len(names) > 2 and i // len(names) % 2:
            order.reverse()
        for name in order:
            src = args.previous_src if name == "previous" else HERE.parent / "src"
            env = dict(
                os.environ,
                PYTHONPATH=str(src.resolve()) + os.pathsep + os.environ["PYTHONPATH"],
            )
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "norm_stats.json"
                cmd = [sys.executable, __file__, args.root, "--child", name, "--output", out]
                start = time.perf_counter()
                result = subprocess.run(
                    cmd, env=env, stdout=subprocess.PIPE, text=True, check=True
                )
                wall = time.perf_counter() - start
                if json.loads(out.read_text()) != expected:
                    raise ValueError(f"Output mismatch in {name}")
                if i:
                    core = float(result.stdout.splitlines()[-1])
                    writer.writerow([i, name, round(wall, 6), round(core, 6), 112])
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
