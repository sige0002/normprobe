"""Run the upstream script with a local output root and no remote checkpoint lookup."""

import argparse
import dataclasses
import time
from pathlib import Path

start = time.perf_counter()
import compute_norm_stats as script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument(
        "--skip", action="store_true", help="Only available on the PR 1100 checkout"
    )
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    config = script._config.get_config(args.config)
    base = "reference"
    extra = {}
    if args.skip:
        base = f"pr-{args.processes}"
        extra = {"num_processes": args.processes, "skip_video_decoding": True}
    if args.workers is not None:
        config = dataclasses.replace(config, num_workers=args.workers)
        base += f"-workers-{args.workers}"
    cfg = dataclasses.replace(
        config,
        assets_base_dir=str(Path(base).resolve()),
        data=dataclasses.replace(config.data, assets=script._config.AssetsConfig()),
    )
    dst = cfg.assets_dirs / cfg.data.repo_id / "norm_stats.json"
    if dst.exists():
        raise FileExistsError(dst)
    # The upstream entry point takes a registered config name. Keep all data,
    # model, shuffle and batching parameters as registered unless overridden.
    script._config.get_config = lambda name: cfg
    imported = time.perf_counter()
    script.main(args.config, **extra)
    end = time.perf_counter()
    print(f"Main {end - imported:.3f} seconds. Including import {end - start:.3f} seconds.")


if __name__ == "__main__":
    main()
