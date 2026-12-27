"""Validate row order before forming overlapping windows, even across files."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


class Local:
    def __init__(self, path):
        self.root = Path(path)
        self.payload = 0

    def json(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def parquets(self):
        return sorted(
            p.relative_to(self.root).as_posix() for p in (self.root / "data").rglob("*.parquet")
        )

    def read(self, name, columns):
        path = self.root / name
        self.payload += path.stat().st_size
        return pq.ParquetFile(path).read(columns=columns)

    def report(self):
        return {"source_bytes": self.payload}


def _index(table, key):
    c = table.column(key)
    if c.null_count or not pa.types.is_integer(c.type):
        raise ValueError(f"Expected non-null integers for {key}")
    return np.asarray(c, dtype=np.int64)


def _vector(table, key):
    x = table.column(key).combine_chunks()
    if not (
        pa.types.is_fixed_size_list(x.type)
        or pa.types.is_list(x.type)
        or pa.types.is_large_list(x.type)
    ):
        raise ValueError(f"Expected dense vectors for {key}")
    if x.null_count or x.type.value_type != pa.float32():
        raise ValueError(f"Expected non-null float32 lists for {key}")
    if not pa.types.is_fixed_size_list(x.type):
        lengths = np.diff(x.offsets.to_numpy())
        if not np.all(lengths == lengths[0]):
            raise ValueError(f"Ragged vectors for {key}")
    values = x.flatten()
    if not len(values) or values.null_count:
        raise ValueError(f"Missing vector entries for {key}")
    a = values.to_numpy().reshape(len(table), -1)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite data in {key}")
    return a


def _project(source, files, columns, workers):
    if workers == 1:
        for name in files:
            yield source.read(name, columns)
        return
    # A bounded queue keeps ordering deterministic and limits in-flight memory.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo = deque()
        for name in files:
            todo.append(pool.submit(source.read, name, columns))
            if len(todo) == workers:
                yield todo.popleft().result()
        while todo:
            yield todo.popleft().result()


class Rows:
    def __init__(self, source, profile, first_files=None, workers=4, progress=None):
        if not 1 <= workers <= 16:
            raise ValueError("Use 1 to 16 file workers")
        self.source = source
        self.progress = progress
        self.workers = 1 if isinstance(source, Local) else workers
        self.profile = profile
        self.info = source.json("meta/info.json")
        self.files = source.parquets()
        if not self.files:
            raise ValueError("No Parquet files in data/")
        if first_files is not None and not 0 < first_files <= len(self.files):
            raise ValueError("Requested file count is outside the dataset")
        self.partial = first_files is not None and first_files < len(self.files)
        self.files = self.files[:first_files]
        self.total = 0
        self.episodes = 0
        self.frame = -1
        self.last_ts = None
        self.last_anchor_episode = -1

    def __iter__(self):
        p = self.profile
        if (
            not isinstance(self.info, dict)
            or not isinstance(self.info.get("codebase_version"), str)
            or not self.info["codebase_version"].startswith(("v2.", "v3."))
        ):
            raise ValueError("Expected LeRobot v2 or v3 metadata")
        fps = self.info["fps"]
        if not (isinstance(fps, (int, float)) and np.isfinite(fps) and fps > 0):
            raise ValueError("Invalid FPS")
        if self.partial and self.info["codebase_version"].startswith("v3"):
            raise ValueError("A v3 file can cut an episode. Omit --first-files")
        tables = _project(self.source, self.files, p.columns, self.workers)
        for number, (file, table) in enumerate(zip(self.files, tables, strict=True), 1):
            n = len(table)
            if not n:
                raise ValueError(f"Empty shard {file}")
            episodes = _index(table, "episode_index")
            frames = _index(table, "frame_index")
            index = _index(table, "index")
            if not np.array_equal(index, self.total + np.arange(n)):
                raise ValueError(f"Missing or reordered global index in {file}")
            delta = np.diff(episodes, prepend=self.episodes - 1)
            expected = np.where(delta == 1, 0, np.r_[self.frame, frames[:-1]] + 1)
            if (
                episodes[0] < 0
                or np.any((delta < 0) | (delta > 1))
                or not np.array_equal(frames, expected)
            ):
                raise ValueError(f"Broken frame or episode order in {file}")
            if self.info["codebase_version"].startswith("v2.") and (
                delta[0] != 1 or np.count_nonzero(delta) != 1
            ):
                raise ValueError("Expected one episode per v2 file")
            ts = np.asarray(table.column("timestamp"))
            if ts.dtype.kind != "f" or not np.isfinite(ts).all():
                raise ValueError(f"Invalid timestamp in {file}")
            previous = ts[0] if self.last_ts is None else self.last_ts
            spacing = np.diff(ts, prepend=np.asarray(previous, dtype=ts.dtype))
            if np.any(np.abs(spacing[delta == 0] - 1.0 / fps) > 1e-4):
                raise ValueError(f"Inconsistent timestamp spacing in {file}")
            self.last_ts = ts[-1]
            x, y = _vector(table, p.state), _vector(table, p.action)
            for key, values in ((p.state, x), (p.action, y)):
                feature = self.info["features"][key]
                if feature["shape"] != [values.shape[1]] or feature["dtype"] != "float32":
                    raise ValueError(f"Metadata shape or dtype mismatch for {key}")
            p.validate(x.shape[1], y.shape[1])
            # Last row serving as an anchor in a complete batch so far.
            end = (self.total + n) // p.batch_size * p.batch_size
            if end > self.total:
                self.last_anchor_episode = int(episodes[end - self.total - 1])
            self.total += n
            self.frame = int(frames[-1])
            self.episodes = int(episodes[-1]) + 1
            if self.progress is not None:
                self.progress(number, len(self.files), self.total)
            yield episodes, x, y
        if not self.partial and (
            self.info["total_frames"] != self.total
            or self.info["total_episodes"] != self.episodes
        ):
            raise ValueError("Dataset totals differ from meta/info.json")


def batches(rows, profile, *, for_inspection=False):
    """Delay a batch until its last anchor's future is known. Keep shard tails."""
    b, h = profile.batch_size, profile.horizon
    transform = profile.inputs if for_inspection else profile.transform
    tail = None
    offsets = np.arange(h)
    for data in chain(rows, [None]):
        final = data is None
        if tail is None:
            if final:
                break
            e, x, y = data
        elif final:
            e, x, y = tail
        else:
            e, x, y = (np.concatenate((a, v)) for a, v in zip(tail, data, strict=True))
        usable = len(e) if final else len(e) - h + 1
        stop = max(0, usable // b * b)
        boundaries = np.flatnonzero(np.diff(e))
        ends = np.r_[boundaries, len(e) - 1]
        for i in range(0, stop, b):
            anchor = np.arange(i, i + b)
            last = ends[np.searchsorted(ends, anchor)]
            raw = anchor[:, None] + offsets
            picked = np.minimum(raw, last[:, None])
            yield (
                *transform(x[i : i + b], y[picked]),
                int(np.count_nonzero(picked != raw)),
            )
        tail = tuple(v[stop:].copy() for v in (e, x, y))
