"""Only opt-in, byte-verified statistics files are used for public comparisons."""

import hashlib
import io

import pytest
import requests

from normprobe import checkpoints
from normprobe.cli import main


def test_pinned_request_and_byte_check(monkeypatch):
    name = "pi0_aloha_sim"
    payload = b'{"norm_stats":{}}'
    token = {
        "url": "https://storage.googleapis.com/openpi-assets/fixture",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    monkeypatch.setitem(checkpoints.CHECKPOINTS, name, token)

    def reply(session, url, **kw):
        assert not session.trust_env
        assert url == token["url"]
        assert not kw["allow_redirects"] and kw["stream"]
        response = requests.Response()
        response.status_code = code
        response.raw = io.BytesIO(payload)
        return response

    monkeypatch.setattr(requests.Session, "get", reply)
    code = 200
    v, pin = checkpoints.fetch(name)
    assert v == {"norm_stats": {}}
    assert pin["bytes"] == len(payload)
    code = 302
    with pytest.raises(ValueError, match="HTTP 302"):
        checkpoints.fetch(name)
    payload += b" "
    code = 200
    with pytest.raises(ValueError, match="unexpected statistics"):
        checkpoints.fetch(name)


def test_duplicate_or_write_request_rejected_before_fetch(monkeypatch, tmp_path):
    monkeypatch.setattr("normprobe.cli.fetch", lambda _: pytest.fail("unexpected request"))
    base = [str(tmp_path), "--profile", "pi0_aloha_sim", "--checkpoint", "pi0_aloha_sim"]
    for invalid in [
        ["--output", str(tmp_path / "unsafe")],
        ["--check", "a.json"],
        ["--checkpoint", "pi0_aloha_sim"],
        ["--budget-mib", "0"],
    ]:
        assert main(base + invalid) == 2
    assert not (tmp_path / "unsafe").exists()
