"""Package an inspection report into a standalone, offline HTML file."""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path


def render(report):
    """Return a self-contained viewer. All input values remain inert JSON."""
    if (
        not isinstance(report, dict)
        or report.get("schema") != "normprobe.inspect.v1"
        or not isinstance(report.get("assets"), dict)
        or not report["assets"]
    ):
        raise ValueError("Expected inspection JSON from --inspect or --checkpoint")
    text = json.dumps(report, allow_nan=False, separators=(",", ":"))
    template = files("normprobe").joinpath("viewer.html").read_text(encoding="utf-8")
    return template.replace("<!--DATA-->", text.replace("<", r"\u003c"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Inspection JSON from --report")
    parser.add_argument("--out", type=Path, required=True, help="New HTML file")
    args = parser.parse_args(argv)
    try:
        if args.out.suffix.lower() != ".html":
            raise ValueError("Use a new .html file for --out")
        page = render(json.loads(args.report.read_text(encoding="utf-8")))
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(page)
    except (OSError, ValueError, RecursionError) as error:
        parser.error(str(error))
    print(f"{args.out} contains the entire inspection JSON, including paths and examples.")


if __name__ == "__main__":
    main()
