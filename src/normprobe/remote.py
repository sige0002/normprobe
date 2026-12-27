"""Read projected Parquet columns from public, commit-pinned Hub datasets."""

from __future__ import annotations

import io
import json
import re
import threading
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from urllib3.exceptions import HTTPError

_HUB = "https://huggingface.co"
_FOOTER_PROBE = 8 * 1024
_WHOLE_FILE_LIMIT = 64 * 1024
_JOIN_GAP = 2 * 1024
_BLOCK = 64 * 1024
_SHA = re.compile(r"[0-9a-f]{40}")
_REPO = re.compile(r"[\w.-]+(?:/[\w.-]+)?", re.ASCII)
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.ASCII)
_REDIRECTS = {301, 302, 303, 307, 308}


class RemoteError(RuntimeError):
    """The public Hub file could not be read within the configured constraints."""


def _path(path: str) -> str:
    if (
        not isinstance(path, str)
        or any(part in ("", ".", "..") for part in path.split("/"))
        or "\\" in path
        or any(ord(char) < 32 or ord(char) == 127 for char in path)
    ):
        raise RemoteError("Invalid dataset path")
    return path


def _hub_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        return (
            parts.scheme == "https"
            and (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))
            and parts.port in (None, 443)
            and parts.username is None
            and parts.password is None
            and not parts.fragment
        )
    except ValueError:
        return False


def _content_length(response: requests.Response) -> int | None:
    encoding = response.headers.get("Content-Encoding", "identity").lower()
    if encoding != "identity":
        raise RemoteError("Hub returned an encoded response to an identity request")
    value = response.headers.get("Content-Length")
    if value is None:
        return None
    if not re.fullmatch(r"[0-9]{1,19}", value) or "Transfer-Encoding" in response.headers:
        raise RemoteError("Hub returned invalid HTTP body framing")
    return int(value)


class Hub:
    """A public Hugging Face dataset pinned to the resolved commit."""

    def __init__(self, repo: str, revision: str = "main", *, budget: int = 128 * 1024**2):
        if not isinstance(repo, str) or not _REPO.fullmatch(repo) or ".." in repo:
            raise RemoteError("Invalid Hugging Face dataset identifier")
        if any(part.startswith(".") or part.endswith(".") for part in repo.split("/")):
            raise RemoteError("Invalid Hugging Face dataset identifier")
        _path(revision)
        if type(budget) is not int or budget <= 0:
            raise RemoteError("Byte budget must be a positive integer")

        self._budget = budget
        self._lock = threading.Lock()
        self._requests = 0
        self._bytes = 0
        self._parquet_bytes = 0
        self._reserved = 0
        self._source_sizes: dict[str, int] = {}
        self._api = f"{_HUB}/api/datasets/{repo}"
        self._dataset = f"{_HUB}/datasets/{repo}"

        fields = "expand%5B%5D=sha&expand%5B%5D=private&expand%5B%5D=gated"
        url = f"{self._api}/revision/{quote(revision, safe='')}?{fields}"
        with requests.Session() as session:
            info, _ = self._json_response(session, url)
        if (
            not isinstance(info, dict)
            or info.get("private") is not False
            or info.get("gated") is not False
        ):
            raise RemoteError("Expected a public, ungated Hugging Face dataset")
        sha = info.get("sha")
        if not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise RemoteError("Hub did not return a valid dataset commit")
        if _SHA.fullmatch(revision) and sha != revision:
            raise RemoteError("Hub returned a different dataset commit")
        self.sha = sha

    def _file_url(self, path: str) -> str:
        return f"{self._dataset}/resolve/{self.sha}/{quote(_path(path), safe='/')}"

    @contextmanager
    def _get(
        self, session: requests.Session, url: str, range_header: str | None = None
    ) -> Iterator[requests.Response]:
        headers = {"Accept-Encoding": "identity"}
        if range_header is not None:
            headers["Range"] = range_header
        for _ in range(6):
            if not _hub_url(url):
                raise RemoteError("Hub returned an untrusted response URL")
            with self._lock:
                self._requests += 1
            try:
                # The adapter streams redirects without consuming their bodies or adding credentials.
                request = requests.Request("GET", url, headers=headers).prepare()
                response = session.get_adapter(url).send(request, stream=True, timeout=(10, 45))
                with response:
                    commit = response.headers.get("X-Repo-Commit")
                    pinned = getattr(self, "sha", None)
                    if pinned is not None and commit is not None and commit != pinned:
                        raise RemoteError("Hub returned a different dataset commit")
                    if response.status_code not in _REDIRECTS:
                        yield response
                        return
                    location = response.headers.get("Location")
                    if not location:
                        raise RemoteError("Hub redirect lacked a destination")
                    url = urljoin(url, location)
            except (requests.RequestException, HTTPError, ValueError):
                raise RemoteError("HTTP request to the Hub failed") from None
        raise RemoteError("Hub exceeded the redirect limit")

    def _payload(
        self, response: requests.Response, length: int | None, *, parquet: bool = False
    ) -> bytes:
        framed = _content_length(response)
        if length is not None and framed is not None and framed != length:
            raise RemoteError("Hub returned a different payload length than expected")
        expected = framed if length is None else length
        with self._lock:
            available = self._budget - self._bytes - self._reserved
            needed = expected if expected is not None else available
            # An unframed range needs one additional byte of budget to detect an overlong body.
            if framed is None and expected is not None:
                needed += 1
            if needed > available or (needed == 0 and expected is None):
                raise RemoteError("Hub byte budget exceeded")
            self._reserved += needed

        result = bytearray()
        try:
            while len(result) < needed:
                block = response.raw.read(min(_BLOCK, needed - len(result)))
                if not block:
                    break
                result.extend(block)
        finally:
            with self._lock:
                self._reserved -= needed
                self._bytes += len(result)
                if parquet:
                    self._parquet_bytes += len(result)

        if expected is None:
            if len(result) == needed:
                raise RemoteError("Hub byte budget exceeded")
        elif len(result) != expected:
            raise RemoteError("Hub returned a truncated or overlong payload")
        return bytes(result)

    def _json_response(self, session: requests.Session, url: str) -> tuple[Any, str | None]:
        with self._get(session, url) as response:
            if response.status_code != 200 or "Content-Range" in response.headers:
                raise RemoteError(
                    f"Expected a complete Hub JSON response, got HTTP {response.status_code}"
                )
            data = self._payload(response, None)
            next_url = response.links.get("next", {}).get("url")
        try:
            return json.loads(data), next_url
        except (ValueError, RecursionError):
            raise RemoteError("Hub returned invalid JSON") from None

    def json(self, name: str) -> Any:
        """Download a JSON document from the pinned dataset."""
        with requests.Session() as session:
            value, _ = self._json_response(session, self._file_url(name))
        return value

    def parquets(self) -> list[str]:
        """List Parquet files beneath the dataset's data directory."""
        base = f"{self._api}/tree/{self.sha}/data"
        url = f"{base}?recursive=true&expand=false"
        expected_path = urlsplit(base).path
        seen: set[str] = set()
        files: set[str] = set()
        with requests.Session() as session:
            while url:
                if not _hub_url(url):
                    raise RemoteError("Hub returned an invalid dataset tree pagination link")
                parts = urlsplit(url)
                if parts.hostname != "huggingface.co" or parts.path != expected_path:
                    raise RemoteError("Hub returned an invalid dataset tree pagination link")
                if url in seen:
                    raise RemoteError("Hub repeated a dataset tree pagination link")
                seen.add(url)
                entries, next_url = self._json_response(session, url)
                if not isinstance(entries, list):
                    raise RemoteError("Hub returned an invalid dataset tree")
                for entry in entries:
                    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                        raise RemoteError("Hub returned an invalid dataset tree entry")
                    path = _path(entry["path"])
                    if not path.startswith("data/"):
                        raise RemoteError("Hub returned a file outside the requested data tree")
                    if entry.get("type") == "file" and PurePosixPath(path).suffix == ".parquet":
                        files.add(path)
                try:
                    url = urljoin(url, next_url) if next_url else ""
                except ValueError:
                    raise RemoteError(
                        "Hub returned an invalid dataset tree pagination link"
                    ) from None
        return sorted(files)

    def read(self, name: str, columns: list[str]) -> pa.Table:
        """Read whole logical columns in the requested order."""
        name = _path(name)
        if not name.startswith("data/") or PurePosixPath(name).suffix != ".parquet":
            raise RemoteError("Expected a Parquet file under the dataset's data directory")
        if any(not isinstance(column, str) for column in columns):
            raise RemoteError("Parquet column names must be strings")
        with requests.Session() as session:
            try:
                source = _ParquetSource(self, session, self._file_url(name))
                metadata, footer_start = source.footer()
                parquet = pq.ParquetFile(source, metadata=metadata)
                indices = []
                for column in dict.fromkeys(columns):
                    matching = [
                        index
                        for index, path in enumerate(parquet.reader.column_paths)
                        if path[0] == column
                    ]
                    if not matching or parquet.schema_arrow.names.count(column) != 1:
                        raise RemoteError(f"Missing or ambiguous Parquet column {column!r}")
                    indices.extend(matching)
                source.prime(_column_ranges(metadata, indices, footer_start))
                if source.read(4) != b"PAR1":
                    raise RemoteError("Parquet file lacks its header magic")
                table = parquet.reader.read_all(column_indices=indices, use_threads=False)
                if table.num_rows != metadata.num_rows:
                    raise RemoteError("Parquet row count differs from its footer")
                result = table.select(columns)
            except (pa.ArrowException, OSError, KeyError, ValueError):
                raise RemoteError(
                    f"Could not decode projected Parquet columns from {name!r}"
                ) from None
        with self._lock:
            if self._source_sizes.setdefault(name, source.size) != source.size:
                raise RemoteError("Hub returned inconsistent sizes for a pinned file")
        return result

    def report(self) -> dict[str, int]:
        """Count HTTP requests and consumed response payload bytes."""
        with self._lock:
            return {
                "requests": self._requests,
                "bytes": self._bytes,
                "parquet_bytes": self._parquet_bytes,
                "source_bytes": sum(self._source_sizes.values()),
            }


def _column_ranges(
    metadata: pq.FileMetaData, indices: list[int], footer_start: int
) -> list[tuple[int, int]]:
    ranges = [(0, 4)]
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        for column_index in indices:
            column = group.column(column_index)
            start = column.data_page_offset
            if column.dictionary_page_offset is not None:
                start = min(start, column.dictionary_page_offset)
            end = start + column.total_compressed_size
            if column.file_path or start < 4 or not start < end <= footer_start:
                raise RemoteError("Parquet column points outside its file data")
            ranges.append((start, end))
    return ranges


class _ParquetSource(io.RawIOBase):
    def __init__(self, hub: Hub, session: requests.Session, url: str):
        self.hub = hub
        self.session = session
        self.url = url
        self.size = 0
        self.etag: str | None = None
        self._position = 0
        self._blocks: dict[int, bytes] = {}
        self._starts: list[int] = []

    def _get_range(self, start: int, end: int | None = None) -> tuple[int, bytes]:
        if end is None:
            request = f"bytes=-{start}"
        else:
            request = f"bytes={start}-{end - 1}"
        with self.hub._get(self.session, self.url, request) as response:
            if response.status_code == 200 and end is None:
                size = _content_length(response)
                if (
                    size is None
                    or not 0 < size <= _WHOLE_FILE_LIMIT
                    or "Content-Range" in response.headers
                ):
                    raise RemoteError("Hub ignored the Parquet byte range")
                first, last = 0, size - 1
            elif response.status_code == 206:
                match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
                if match is None or any(len(value) > 19 for value in match.groups()):
                    raise RemoteError("Hub returned an invalid Content-Range")
                first, last, size = (int(value) for value in match.groups())
                wanted = (max(0, size - start), size - 1) if end is None else (start, end - 1)
                if (first, last) != wanted or not 0 <= first <= last < size:
                    raise RemoteError(
                        "Hub returned a different Parquet byte range than requested"
                    )
            else:
                raise RemoteError(
                    f"Hub did not honor the Parquet byte range (HTTP {response.status_code})"
                )
            etag = response.headers.get("ETag")
            if self.size and (
                self.size != size or (self.etag is not None and self.etag != etag)
            ):
                raise RemoteError("Hub returned inconsistent Parquet file metadata")
            self.size = size
            self.etag = etag
            return first, self.hub._payload(response, last - first + 1, parquet=True)

    def footer(self) -> tuple[pq.FileMetaData, int]:
        start, tail = self._get_range(_FOOTER_PROBE)
        if len(tail) < 8 or tail[-4:] != b"PAR1":
            raise RemoteError("Remote file lacks the Parquet footer magic")
        footer_length = int.from_bytes(tail[-8:-4], "little") + 8
        footer_start = self.size - footer_length
        if footer_start < 4 or footer_length <= 8:
            raise RemoteError("Remote file has an invalid Parquet footer length")
        self._blocks[start] = tail
        if footer_start < start:
            _, earlier = self._get_range(footer_start, start)
            self._blocks[footer_start] = earlier
            tail = earlier + tail
        return pq.read_metadata(pa.BufferReader(tail[-footer_length:])), footer_start

    def prime(self, ranges: list[tuple[int, int]]) -> None:
        merged: list[tuple[int, int]] = []
        for start, end in sorted(ranges):
            if merged and start <= merged[-1][1] + _JOIN_GAP:
                previous, last = merged.pop()
                merged.append((previous, max(last, end)))
            else:
                merged.append((start, end))

        cached_start = min(self._blocks)
        for start, end in merged:
            if start < cached_start:
                _, data = self._get_range(start, min(end, cached_start))
                self._blocks[start] = data
        self._starts = sorted(self._blocks)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self._position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek origin")
        if offset < 0:
            raise ValueError("Negative seek position")
        self._position = offset
        return offset

    def read(self, size: int = -1) -> bytes:
        start = self._position
        end = self.size if size < 0 else min(start + size, self.size)
        chunks = []
        while start < end:
            index = bisect_right(self._starts, start) - 1
            if index < 0:
                raise RemoteError("Parquet reader requested bytes outside projected columns")
            offset = self._starts[index]
            data = self._blocks[offset]
            chunk = data[start - offset : end - offset]
            if not chunk:
                raise RemoteError("Parquet reader requested bytes outside projected columns")
            chunks.append(chunk)
            start += len(chunk)
        self._position = start
        return b"".join(chunks)
