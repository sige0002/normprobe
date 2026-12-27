"""Analytic examples and a scalar reference implementation of the window semantics."""

import itertools
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from normprobe import PRESETS, Local, Profile, calculate, differences
from normprobe.cli import main
from normprobe.reader import batches
from normprobe.stats import Stats

P = Profile("custom", 3, 2, (0,))
COLS = ("observation.state", "action")


def build(root, *, v2=False, cut=2, bad=None):
    episodes = [0, 0, 0, 1, 1]
    frames = [0, 1, 2, 0, 1]
    info = {
        "codebase_version": "v2.1" if v2 else "v3.0",
        "total_frames": 5,
        "total_episodes": 2,
        "fps": 10,
        "features": {key: {"shape": [2], "dtype": "float32"} for key in COLS},
    }
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text(json.dumps(info))
    cols = {
        COLS[0]: pa.array([[i, 2] for i in range(5)], type=pa.list_(pa.float32(), 2)),
        COLS[1]: pa.array([[i * 10, i] for i in range(5)], type=pa.list_(pa.float32())),
        "episode_index": episodes,
        "frame_index": frames,
        "index": list(range(5)),
        "timestamp": np.array(frames, dtype=np.float32) / 10 + 0.01,
        "unused": pa.array([b"image"] * 5),
    }
    if bad:
        cols.update(bad)
    t = pa.table(cols)
    (root / "data/a").mkdir(parents=True)
    for j, sub in enumerate((t.slice(0, cut), t.slice(cut))):
        pq.write_table(sub, root / f"data/a/file-{j}.parquet")
    return Local(root)


def test_episodes_and_drop_last(tmp_path):
    doc, r = calculate(build(tmp_path), P)
    assert r["discarded_anchors"] == 1
    # The fifth row is excluded as an anchor but present in the future of the fourth.
    assert r["actions"]["vectors"] == 12 and r["padded_actions"] == 4
    assert r["state"]["constant_axes"] == [1]
    assert doc["norm_stats"]["state"]["mean"] == [1.5, 2]
    raw = np.array([[0, 10, 20], [10, 20, 20], [20, 20, 20], [30, 40, 40]])
    expected = [(raw - np.arange(4)[:, None]).mean(), raw.mean() / 10]
    np.testing.assert_allclose(doc["norm_stats"]["actions"]["mean"], expected, rtol=1e-6)


@pytest.mark.parametrize("seed", range(12))
def test_shard_boundaries_vs_plain_loop(seed):
    rng = np.random.default_rng(seed)
    lens = rng.integers(1, 14, size=9)
    episode = np.repeat(np.arange(len(lens)), lens)
    n = len(episode)
    x = rng.normal(size=(n, 4)).astype(np.float32)
    y = rng.normal(size=(n, 3)).astype(np.float32)
    cuts = np.unique(np.r_[0, rng.integers(1, n, size=15), n])
    chunks = [(episode[i:j], x[i:j], y[i:j]) for i, j in itertools.pairwise(cuts)]
    h = int(rng.integers(1, 40))
    b = int(rng.integers(1, 12))
    expected = []
    pads = 0
    for t in range(n // b * b):
        end = np.flatnonzero(episode == episode[t])[-1]
        window = []
        for step in range(h):
            v = y[min(t + step, end)].copy()
            pads += int(t + step > end)
            v[[0, 2]] -= x[t, [0, 2]]
            window.append(v)
        expected.append(window)
    found = list(batches(chunks, Profile("manual", h, b, (0, 2))))
    np.testing.assert_array_equal(np.concatenate([r[0] for r in found]), x[: len(expected)])
    np.testing.assert_array_equal(np.concatenate([r[1] for r in found]), np.array(expected))
    assert sum(r[2] for r in found) == pads


def test_openpi_range_growth_drops_counts():
    for mode, n in [("openpi", 99), ("keep-counts", 0)]:
        s = Stats(mode)
        x = np.array([0] * 99 + [1], dtype=np.float32).reshape(-1, 1)
        s.update(x)
        s.update(np.array([[2]], dtype=np.float32))
        out, report = s.finish()
        assert report["missing_histogram_counts"] == [n]
        assert out["q01"][0] == pytest.approx(0 if not n else 2, abs=0.001)


def test_constant_and_cancellation():
    s = Stats()
    s.update(np.array([[1, 10000], [1, 10000.1]], np.float32))
    _, r = s.finish()
    assert r["constant_axes"] == [0]
    assert r["zero_std_despite_variation"] == [1]


def test_aloha_grippers_absolute_and_axis_flips():
    p = PRESETS["pi0_aloha_pen_uncap"]
    x = np.full((1, 14), 0.5, np.float32)
    y = np.ones((1, 3, 14), np.float32)
    s, a = p.transform(x, y)
    assert s.dtype == a.dtype == np.float32
    assert s[0, 1] == s[0, 8] == -0.5 and a[0, 1, 2] == -0.5
    assert a[0, 0, 0] == 0.5
    assert a[0, 0, 6] == pytest.approx(1.491 - 0.5476)
    assert a[0, 0, 13] == a[0, 0, 6]
    np.testing.assert_array_equal(x, 0.5)
    np.testing.assert_array_equal(y, 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"index": [0, 1, 4, 3, 4]},
        {"index": [0.0, 1.0, 2.0, 3.0, 4.0]},
        {"episode_index": [0, 0, 0, 2, 2]},
        {"frame_index": [0, 1, 3, 0, 1]},
        {"timestamp": [0, 0.10008, 0.19992, 0, 0.1]},
        {"timestamp": [0, 0.1, None, 0, 0.1]},
        {"timestamp": [0, 0.1, 0.2, np.nan, 0.1]},
        {"action": pa.array([[0.0, 1.0]] * 5)},
        {"action": pa.array([[0.0, 1.0]] * 4 + [[1]], type=pa.list_(pa.float32()))},
        {"action": pa.array([[0.0, 1.0]] * 4 + [[1, np.inf]], type=pa.list_(pa.float32()))},
    ],
)
def test_inconsistent_shard(tmp_path, bad):
    with pytest.raises(ValueError):
        calculate(build(tmp_path, bad=bad), P)


def test_partial(tmp_path):
    src = build(tmp_path, v2=True, cut=3)
    _, r = calculate(src, P, first_files=1)
    assert r["partial"] and r["frames"] == 3
    assert calculate(Local(tmp_path), P)[1]["episodes"] == 2
    with pytest.raises(ValueError, match="v3"):
        path = tmp_path / "meta/info.json"
        path.write_text(path.read_text().replace("v2.1", "v3.0"))
        calculate(src, P, first_files=1)


@pytest.mark.parametrize("axis", [(4,), (0, 0), (-1,)])
def test_invalid_delta(tmp_path, axis):
    with pytest.raises(ValueError):
        calculate(build(tmp_path), Profile("custom", 4, 1, axis))


def test_bad_stats(tmp_path):
    doc, _ = calculate(build(tmp_path), P)
    assert differences(doc, doc) == []
    alt = deepcopy(doc)
    alt["norm_stats"]["state"]["mean"][0] += 0.1
    assert differences(doc, alt)[0]["field"] == "state.mean[0]"
    alt["norm_stats"]["actions"]["std"][0] = -1e-7
    with pytest.raises(ValueError):
        differences(doc, alt, atol=999)
    alt = deepcopy(doc)
    alt["norm_stats"]["action"] = {}
    with pytest.raises(ValueError):
        differences(doc, alt)
    alt = deepcopy(doc)
    alt["norm_stats"]["actions"]["q01"][0] = 500
    with pytest.raises(ValueError):
        differences(doc, alt)


def test_cli(tmp_path: Path, capsys):
    build(tmp_path)
    dst = tmp_path / "stats.json"
    report = tmp_path / "report.json"
    cmd = [
        str(tmp_path),
        "--profile",
        "custom",
        "--delta",
        "0",
        "--horizon",
        "3",
        "--batch-size",
        "2",
    ]
    assert main(cmd + ["-o", str(dst), "--report", str(report)]) == 0
    before = dst.read_bytes()
    assert json.loads(report.read_text())["padded_actions"] == 4
    assert main(cmd + ["--check", str(dst), "--atol", "0"]) == 0
    assert main(cmd + ["-o", str(dst)]) == 2
    assert dst.read_bytes() == before
    cmd[4] = "none"
    assert main(cmd + ["--check", str(dst)]) == 1
    assert "actions.mean" in capsys.readouterr().out
    assert main(cmd + ["--first-files", "1", "-o", str(tmp_path / "subset")]) == 2
    dst.write_text('{"x":1,"x":2}')
    assert main(cmd + ["--check", str(dst)]) == 2


def test_audit_uses_transformed_padded_inputs(tmp_path):
    source = build(tmp_path)
    doc, audit = calculate(source, P, audit_quantiles=True)
    assert doc == calculate(source, P)[0]
    assert audit["episodes_without_anchors"] == []
    actual = audit["actions"]["quantile_audit"]
    raw = np.array([[0, 10, 20], [10, 20, 20], [20, 20, 20], [30, 40, 40]])
    ref = np.stack([raw - np.arange(4)[:, None], raw / 10], axis=2).reshape(-1, 2)
    for field, q in (("q01", 0.01), ("q99", 0.99)):
        expected = np.quantile(ref, q, axis=0)
        np.testing.assert_allclose(actual[field]["empirical"], expected)
        np.testing.assert_allclose(
            actual[field]["absolute_error"], abs(expected - doc["norm_stats"]["actions"][field])
        )
    _, detail = calculate(source, Profile("custom", 1, 3))
    assert detail["episodes_without_anchors"] == [1]


def test_quantile_audit_limits_and_count_loss():
    from normprobe.audit import QuantileAudit

    probe = QuantileAudit(1)
    stats = Stats()
    for lo in (0, 1):
        x = np.repeat(np.array([lo, lo + 1], np.float32), 16).reshape(-1, 1)
        stats.update(x)
        probe.add(x, x[:, None])
    estimated, diag = stats.finish()
    assert diag["missing_histogram_counts"] == [16]
    result = probe.compare("state", estimated)
    assert result["q01"]["empirical"] == [0.0]
    assert result["q01"]["absolute_error"] == pytest.approx([0.9996])
    with pytest.raises(ValueError, match="buffer exceeded"):
        probe.add(x, np.zeros((262144, 1), np.float32))
    with pytest.raises(ValueError, match="positive"):
        QuantileAudit(0)


@pytest.mark.parametrize("size", [32, 256, 1600, 25000])
def test_bin_counts_versus_explicit_numpy_histogram(size):
    from normprobe.stats import BINS, _bin_counts

    rng = np.random.default_rng(size)
    for lo, hi in [
        (0, 1),
        (-1, 1),
        (0, 0),
        (2, 2),
        (1e5, 1e5),
        (1e-32, 1e-31),
        (-1e30, 1e30),
        (1, 1 + 2**-23),
        (-1.0, -0.99),
    ]:
        lo, hi = (float(np.float32(v)) for v in (lo, hi))
        for pad in (0, 1e-10):
            edges = np.linspace(lo - pad, hi + pad, BINS + 1)
            column = rng.uniform(lo, hi, size).astype(np.float32)
            column[::2] = rng.choice(edges, len(column[::2])).astype(np.float32).clip(lo, hi)
            column[:2] = [lo, hi]
            np.testing.assert_array_equal(
                _bin_counts(column, edges), np.histogram(column, bins=edges)[0]
            )


def _custom_cli(tmp_path):
    build(tmp_path)
    return [
        str(tmp_path),
        "--profile",
        "custom",
        "--delta",
        "0",
        "--horizon",
        "3",
        "--batch-size",
        "2",
    ]


def test_quantile_limit_blocks_even_matching_asset(tmp_path):
    cmd = _custom_cli(tmp_path)
    src = tmp_path / "existing.json"
    dst = tmp_path / "new.json"
    audit = tmp_path / "audit.json"
    assert main(cmd + ["-o", str(src)]) == 0
    args = cmd + ["--check", str(src), "--atol", "0", "-o", str(dst)]
    assert main(args + ["--max-quantile-error", "0", "--report", str(audit)]) == 3
    assert not dst.exists()
    report = json.loads(audit.read_text())
    assert report["differences"] == []
    violations = report["quantile_limit"]["exceeded"]
    assert {v["source"] for v in violations} == {"computed", "file"}
    worst = max(v["absolute_error"] for v in violations)
    assert worst > 0
    # Equality with the requested limit is allowed.
    assert main(args + ["--max-quantile-error", str(worst)]) == 0
    assert dst.read_bytes() == src.read_bytes()


def test_quantile_limit_checks_file_independently(tmp_path):
    cmd = _custom_cli(tmp_path)
    src = tmp_path / "existing.json"
    dst = tmp_path / "new.json"
    audit = tmp_path / "audit.json"
    assert main(cmd + ["-o", str(src)]) == 0
    doc = json.loads(src.read_text())
    doc["norm_stats"]["state"]["q99"][0] += 1000
    src.write_text(json.dumps(doc))
    args = cmd + ["--check", str(src), "--max-quantile-error", "100", "-o", str(dst)]
    assert main(args + ["--atol", "2000", "--report", str(audit)]) == 3
    (issue,) = json.loads(audit.read_text())["quantile_limit"]["exceeded"]
    assert issue["source"] == "file" and issue["field"] == "state.q99[0]"
    assert main(args) == 1  # Mismatch takes priority over the quantile limit.
    assert not dst.exists()


def test_quantile_limit_without_file(tmp_path):
    cmd = _custom_cli(tmp_path)
    dst = tmp_path / "new.json"
    args = cmd + ["-o", str(dst), "--max-quantile-error"]
    for value in ("-1", "nan", "inf"):
        assert main(args + [value]) == 2
    assert main(args + ["0"]) == 3
    assert not dst.exists()
    assert main(args + ["0", "--audit-mib", "0"]) == 2
    assert main(args + ["1000"]) == 0
    assert dst.exists()
