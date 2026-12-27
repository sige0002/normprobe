"""Count Parquet body bytes returned by the standard HF file object's range reader."""

import time

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from huggingface_hub.hf_file_system import HfFileSystemFile

repo = "physical-intelligence/aloha_pen_uncap_diverse"
revision = "e82d8b40b8ac66c0b40273dd80a077dfc40b732e"
path = "data/chunk-000/episode_000000.parquet"
cols = ["observation.state", "action", "index", "episode_index", "frame_index", "timestamp"]
original = HfFileSystemFile._fetch_range
sizes = []


def counted(self, start, end):
    result = original(self, start, end)
    sizes.append(len(result))
    return result


HfFileSystemFile._fetch_range = counted
expected = pq.ParquetFile("ds/" + repo + "/" + path).read(columns=cols)
for options in ({"cache_type": "none"}, {}):
    sizes.clear()
    fs = HfFileSystem(token=False, skip_instance_cache=True)
    t = time.monotonic()
    with fs.open(f"datasets/{repo}@{revision}/{path}", "rb", **options) as stream:
        values = pq.ParquetFile(stream).read(columns=cols)
    assert values.equals(expected)
    print(options, len(sizes), sum(sizes), time.monotonic() - t, flush=True)
