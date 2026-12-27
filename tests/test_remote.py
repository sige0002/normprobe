import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests

from normprobe.remote import Hub, RemoteError

_SHA = "a" * 40
_REPO = "example/robot"
_FILE = "data/chunk-000/one.parquet"
_OTHER_FILE = "data/chunk-001/two.parquet"
_COLUMNS = ["frame_index", "observation.state", "observation"]


def _payload(*, large_footer=False):
    random_bytes = random.Random(0)
    table = pa.table(
        {
            "observation.state": [[float(index), -1.0] for index in range(9)],
            "camera": [random_bytes.randbytes(65_536) for _ in range(9)],
            "observation": [{"state": index} for index in range(9)],
            "frame_index": list(range(9)),
        }
    )
    if large_footer:
        table = table.replace_schema_metadata({b"extra": b"X" * 16_384})
    stream = io.BytesIO()
    pq.write_table(table, stream, row_group_size=3, compression="NONE")
    return stream.getvalue(), table


def _response(body=b"", *, status=200, **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update({"Content-Length": str(len(body)), **headers})
    response.raw = io.BytesIO(body)
    return response


class FakeHub:
    def __init__(self, monkeypatch):
        self.requests = []
        self.replies = []
        self.data, self.table = _payload()
        self.info = {"sha": _SHA, "private": False, "gated": False}
        self.parquet_response = self._range_response
        self.redirect = "https://cas-bridge.xethub.hf.co/file?token=signed"
        monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", self.send)

    def _range_response(self, request):
        start, stop = request.headers["Range"].removeprefix("bytes=").split("-")
        if start:
            first, last = int(start), int(stop)
        else:
            first, last = max(0, len(self.data) - int(stop)), len(self.data) - 1
        return _response(
            self.data[first : last + 1],
            status=206,
            **{"Content-Range": f"bytes {first}-{last}/{len(self.data)}", "ETag": '"original"'},
        )

    def send(self, request, **options):
        assert options["stream"] is True
        assert request.headers["Accept-Encoding"] == "identity"
        assert "Authorization" not in request.headers
        assert "Cookie" not in request.headers
        self.requests.append(request)
        parts = urlsplit(request.url)
        resolve_path = f"/datasets/{_REPO}/resolve/{_SHA}/"
        tree_path = f"/api/datasets/{_REPO}/tree/{_SHA}/data"
        if parts.hostname == "cas-bridge.xethub.hf.co":
            response = self.parquet_response(request)
        elif parts.path == f"/api/datasets/{_REPO}/revision/main":
            response = _response(json.dumps(self.info).encode())
        elif parts.path == tree_path and "cursor=" not in parts.query:
            body = [
                {"path": _OTHER_FILE, "type": "file"},
                {"path": "data/chunk-000", "type": "directory"},
            ]
            response = _response(
                json.dumps(body).encode(),
                Link=f'<https://huggingface.co{tree_path}?recursive=true&cursor=next>; rel="next"',
            )
        elif parts.path == tree_path:
            body = [
                {"path": _FILE, "type": "file"},
                {"path": "data/ignored.txt", "type": "file"},
            ]
            response = _response(json.dumps(body).encode())
        elif parts.path == f"{resolve_path}meta/info.json":
            response = _response(b'{"fps":10}')
        elif parts.path in (resolve_path + _FILE, resolve_path + _OTHER_FILE):
            response = _response(status=302, Location=self.redirect)
        else:
            pytest.fail(f"Unexpected request to {parts.path}")
        self.replies.append(response)
        return response


@pytest.fixture
def fake(monkeypatch):
    return FakeHub(monkeypatch)


def test_pinned_listing_literal_projection_and_report(fake):
    hub = Hub(_REPO)
    assert hub.sha == _SHA
    assert hub.json("meta/info.json") == {"fps": 10}
    assert hub.parquets() == [_FILE, _OTHER_FILE]
    assert hub.read(_FILE, _COLUMNS).equals(fake.table.select(_COLUMNS))
    report = hub.report()
    assert report["requests"] == len(fake.requests)
    assert report["bytes"] > report["parquet_bytes"]
    assert report["parquet_bytes"] < len(fake.data) // 20
    assert report["source_bytes"] == len(fake.data)
    assert any(
        request.headers.get("Range", "").startswith("bytes=-") for request in fake.requests
    )


def test_concurrent_projections_with_large_footer(fake):
    fake.data, fake.table = _payload(large_footer=True)
    hub = Hub(_REPO)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda path: hub.read(path, _COLUMNS), [_FILE, _OTHER_FILE]))
    assert all(result.equals(fake.table.select(_COLUMNS)) for result in results)
    assert hub.report()["source_bytes"] == len(fake.data) * 2
    assert hub.report()["parquet_bytes"] < len(fake.data) * 2 // 8


def test_small_whole_file_is_allowed(fake):
    stream = io.BytesIO()
    expected = pa.table({"frame_index": [1, 2, 3]})
    pq.write_table(expected, stream)
    fake.data = stream.getvalue()
    fake.parquet_response = lambda request: _response(fake.data)
    hub = Hub(_REPO)
    assert hub.read(_FILE, ["frame_index"]).equals(expected)
    assert hub.report()["parquet_bytes"] == len(fake.data)


@pytest.mark.parametrize("columns", [[], ["frame_index", "frame_index"]])
def test_empty_or_repeated_projected_columns(fake, columns):
    hub = Hub(_REPO)
    assert hub.read(_FILE, columns).equals(fake.table.select(columns))


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("wrong-range", "different Parquet byte range"),
        ("bad-length", "different payload length"),
        ("truncated", "truncated or overlong payload"),
        ("large-whole-file", "ignored the Parquet byte range"),
        ("different-etag", "inconsistent Parquet file metadata"),
        ("non-parquet", "Parquet footer magic"),
    ],
)
def test_refuses_invalid_range_responses(fake, failure, error):
    def broken(request):
        response = fake._range_response(request)
        if failure == "wrong-range":
            response.headers["Content-Range"] = "bytes 3-7/9"
        elif failure == "bad-length":
            response.headers["Content-Length"] = "9"
        elif failure == "truncated":
            response.raw = io.BytesIO(b"x")
        elif failure == "large-whole-file":
            return _response(fake.data)
        elif failure == "different-etag" and not request.headers["Range"].startswith("bytes=-"):
            response.headers["ETag"] = '"changed"'
        elif failure == "non-parquet":
            response.raw = io.BytesIO(b"x" * int(response.headers["Content-Length"]))
        return response

    fake.parquet_response = broken
    hub = Hub(_REPO)
    with pytest.raises(RemoteError, match=error) as caught:
        hub.read(_FILE, _COLUMNS)
    assert "token=signed" not in str(caught.value)
    assert hub.report()["source_bytes"] == 0


def test_budget_blocks_parquet_body(fake):
    hub = Hub(_REPO, budget=512)
    with pytest.raises(RemoteError, match="byte budget"):
        hub.read(_FILE, _COLUMNS)
    assert hub.report()["parquet_bytes"] == 0
    assert 0 < hub.report()["bytes"] < 512


def test_untrusted_redirect_and_invalid_paths(fake):
    hub = Hub(_REPO)
    before = len(fake.requests)
    with pytest.raises(RemoteError, match="Invalid dataset path"):
        hub.json("../info.json")
    with pytest.raises(RemoteError, match="Invalid dataset path"):
        hub.read("data/../one.parquet", _COLUMNS)
    assert len(fake.requests) == before
    fake.redirect = "https://huggingface.co.evil.example/file?token=signed"
    with pytest.raises(RemoteError, match="untrusted response URL"):
        hub.read(_FILE, _COLUMNS)
    assert len(fake.requests) == before + 1


@pytest.mark.parametrize("field", ["private", "gated"])
def test_private_or_gated_dataset_is_rejected(fake, field):
    fake.info[field] = True
    with pytest.raises(RemoteError, match="public, ungated"):
        Hub(_REPO)
