"""Download the fixed inputs for the local end-to-end comparisons into a NEW directory."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PINS = {
    "sim": (
        "lerobot/aloha_sim_transfer_cube_human",
        "8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed",
        None,
    ),
    "pen": (
        "physical-intelligence/aloha_pen_uncap_diverse",
        "e82d8b40b8ac66c0b40273dd80a077dfc40b732e",
        1,
    ),
    "libero": ("physical-intelligence/libero", "a4336d589d589045d1c56423ffdf3b88a0e19b1f", 6),
}


def fetch(key):
    repo, pin, limit = PINS[key]
    root = Path("ds") / repo
    root.mkdir(parents=True, exist_ok=False)
    entries = json.loads((Path(__file__).parent / "fixture-hashes.json").read_text())[key]

    def get(path):
        url = f"https://huggingface.co/datasets/{repo}/resolve/{pin}/{path}"
        target = root / path
        target.parent.mkdir(exist_ok=True, parents=True)
        partial = target.with_suffix(".part")
        h = hashlib.sha256()
        with requests.get(url, stream=True, timeout=60) as response, partial.open("xb") as out:
            response.raise_for_status()
            for part in response.iter_content(1024**2):
                h.update(part)
                out.write(part)
        if h.hexdigest() != entries[path]:
            raise ValueError(f"Upstream file changed at {path}")
        partial.rename(target)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, entries))
    if limit:
        ep = root / "meta/episodes.jsonl"
        lines = ep.read_text().strip().splitlines()[:limit]
        ep.write_text("\n".join(lines) + "\n")
        info = root / "meta/info.json"
        meta = json.loads(info.read_text())
        meta.update(
            total_frames=sum(json.loads(line)["length"] for line in lines),
            total_episodes=limit,
            splits={"train": f"0:{limit}"},
        )
        info.write_text(json.dumps(meta, indent=1))
    print("Prepared", root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixture", choices=list(PINS))
    fetch(p.parse_args().fixture)
