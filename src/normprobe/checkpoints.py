"""Fetch only explicitly requested, versioned OpenPI statistics files."""

import hashlib
import json
from pathlib import Path

import requests

CHECKPOINTS = json.loads(
    Path(__file__).with_name("checkpoints.json").read_text(encoding="utf-8")
)


def fetch(name):
    pin = CHECKPOINTS[name]
    with requests.Session() as session:
        session.trust_env = False
        with session.get(
            pin["url"],
            headers={"Accept-Encoding": "identity"},
            timeout=(10, 30),
            stream=True,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise ValueError(f"cannot read {name} statistics (HTTP {response.status_code})")
            payload = response.raw.read(16 * 1024 + 1)
    if hashlib.sha256(payload).hexdigest() != pin["sha256"]:
        raise ValueError(f"unexpected statistics contents for {name}")
    return json.loads(payload), dict(**pin, bytes=len(payload))
