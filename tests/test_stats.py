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


def _asset(width=2, q=True):
    pair = {
        "mean": [0.0, 2.0] + [0.0] * (width - 2),
        "std": [1.0, 0.0] + [0.0] * (width - 2),
        "q01": [0.0, 0.0] + [0.0] * (width - 2) if q else None,
        "q99": [10.0, 4.0] + [0.0] * (width - 2) if q else None,
    }
    return {"norm_stats": {"state": pair, "actions": deepcopy(pair)}}


def test_inspect_assets_matches_explicit_windows(tmp_path):
    from normprobe import inspect_assets

    raw = np.array([[0, 10, 20], [10, 20, 20], [20, 20, 20], [30, 40, 40]])
    transformed = np.stack([raw - np.arange(4)[:, None], raw / 10], axis=2)
    orig = _asset(32)
    other = _asset(q=False)
    report = inspect_assets(
        build(tmp_path), P, {"pi": orig, "other": other}, normalization="zscore"
    )
    o = report["assets"]["pi"]
    assert o["state"]["observed_span_le_epsilon"] == [1]
    assert o["actions"]["scale_le_epsilon"] == [1]
    assert o["actions"]["ignored_zero_axes"] == 30
    expected = (transformed - [0, 2]) / np.array([1 + 1e-6, 1e-6])
    mask = np.abs(expected) > 3
    assert o["actions"]["beyond"] == mask.sum()
    assert o["actions"]["beyond_by_offset"] == mask.sum(axis=(0, 2)).tolist()
    peak = o["actions"]["axes"][0]["peak"]
    assert (
        peak["episode_index"],
        peak["frame_index"],
        peak["offset"],
        peak["source_frame_index"],
    ) == (1, 0, 1, 1)
    np.testing.assert_allclose(peak["normalized"], expected[3, 1, 0])
    assert report["assets"]["other"]["actions"]["outside_quantiles"] is None
    assert report["padded_actions"] == 4 and report["discarded_anchors"] == 1
    assert orig == _asset(32)
    q = inspect_assets(Local(tmp_path), P, {"x": orig}, normalization="quantile")
    ref = (transformed / np.array([10 + 1e-6, 4 + 1e-6])) * 2 - 1
    assert q["assets"]["x"]["actions"]["beyond"] == (np.abs(ref) > 1).sum()
    assert q["assets"]["x"]["actions"]["outside_quantiles"] == (transformed > [10, 4]).sum()


def test_checkpoint_guardrails(tmp_path):
    from normprobe import inspect_assets

    source = build(tmp_path)
    for key, value in [
        ("std", [1, -1]),
        ("std", [True, 1]),
        ("std", [1, 1, 2]),
        ("mean", [0]),
        ("mean", [1, 2, 0]),
        ("q01", None),
        ("q01", [20, 20]),
        ("q99", [0, float("inf")]),
    ]:
        bad = _asset()
        bad["norm_stats"]["actions"][key] = value
        with pytest.raises(ValueError):
            inspect_assets(source, P, {"bad": bad}, normalization="zscore")
    for doc in [{}, {"x": {}}, {"x": _asset(q=False)}]:
        with pytest.raises(ValueError):
            inspect_assets(source, P, doc, normalization="quantile")
    with pytest.raises(ValueError, match="Custom profiles"):
        inspect_assets(source, P, {"test": _asset()})


def test_read_only_cli(tmp_path):
    build(tmp_path)
    path = tmp_path / "original.json"
    path.write_text(json.dumps(_asset(32)))
    args = [
        str(tmp_path),
        "--profile",
        "custom",
        "--batch-size",
        "2",
        "--horizon",
        "3",
        "--delta",
        "0",
        "--normalization",
        "quantile",
    ]
    dest = tmp_path / "details.json"
    assert main(args) == 2
    args.extend(["--inspect", str(path)])
    assert main(args + ["--report", str(dest)]) == 0
    assert json.loads(dest.read_text())["assets"][str(path)]["actions"]["stored_width"] == 32
    assert main(args + ["--report", str(dest)]) == 2
    assert main(args + ["-o", str(tmp_path / "unsafe.json")]) == 2
    assert not (tmp_path / "unsafe.json").exists()
    assert main(args + ["--check", str(path)]) == 2
    assert main(args + ["--inspect", str(path)]) == 2
    assert json.loads(path.read_text()) == _asset(32)


def test_aloha_inspection_applies_normalization_before_float32_collation(tmp_path):
    from normprobe import inspect_assets

    # A real gripper value from row 5600 of the simulated transfer dataset.
    # At a deliberately chosen q01 the float32 cast hides the excursion.
    command = 0.19392669200897217
    before = command * (1.4910 + 0.6213) - 0.6213 - 0.5476
    boundary = float(np.float32(before))
    assert before < boundary
    vectors = np.full((5, 14), command, dtype=np.float32)
    profile = Profile("custom", 3, 2, (), True)
    data = build(
        tmp_path,
        bad={key: pa.array(vectors.tolist(), type=pa.list_(pa.float32(), 14)) for key in COLS},
    )
    path = tmp_path / "meta/info.json"
    info = json.loads(path.read_text())
    for spec in info["features"].values():
        spec["shape"] = [14]
    path.write_text(json.dumps(info))
    asset = _asset(14)
    pair = asset["norm_stats"]["actions"]
    pair["q01"][6], pair["q99"][6] = boundary, 2.0
    audit = inspect_assets(data, profile, {"case": asset}, normalization="quantile")
    grip = audit["assets"]["case"]["actions"]["axes"][6]
    assert grip["peak"]["value"] == before
    assert grip["beyond"] == grip["outside_quantiles"] == 12
    _, actions = profile.transform(vectors, vectors[:, None, :])
    assert actions.dtype == np.float32
    assert float(actions[0, 0, 6]) == boundary


def test_inspection_discloses_entire_omitted_episode(tmp_path, capsys):
    from normprobe import inspect_assets

    source = build(tmp_path)
    profile = Profile("custom", 2, 3, ())
    result = inspect_assets(source, profile, {"stats": _asset()}, normalization="zscore")
    assert result["discarded_anchors"] == 2
    assert result["episodes_without_anchors"] == [1]
    asset = tmp_path / "stats.json"
    asset.write_text(json.dumps(_asset()))
    code = main(
        [
            str(tmp_path),
            "--profile",
            "custom",
            "--horizon",
            "2",
            "--batch-size",
            "3",
            "--delta",
            "none",
            "--normalization",
            "zscore",
            "--inspect",
            str(asset),
        ]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "2 excluded by drop_last" in text
    assert "episodes with no training anchors · [1]" in text


@pytest.mark.parametrize("batch_size", [16, 500, 1600])
def test_openpi_native_uses_local_numpy_bin_edges_including_collapsed_cells(batch_size):
    from normprobe.stats import BINS

    rng = np.random.default_rng(76)
    stats = Stats("openpi-native")
    for i in range(4):
        data = rng.standard_normal((batch_size, 3)).astype(np.float32)
        data[:, 1] = np.float32(1.0)
        data[:, 2] = np.float32(2.0)
        data[0, 1] = np.nextafter(np.float32(1.0), np.float32(2.0))
        data[0, 0] = np.float32(20 * (i + 1))
        stats.update(data)
        for axis, col in enumerate(data.T):
            if i == 0:
                expected = np.linspace(col.min() - 1e-10, col.max() + 1e-10, BINS + 1)
            else:
                expected = np.linspace(stats.low[axis], stats.high[axis], BINS + 1)
            assert stats.edges[axis].dtype == expected.dtype
            np.testing.assert_array_equal(stats.edges[axis], expected)
            from normprobe.stats import _bin_counts

            np.testing.assert_array_equal(
                _bin_counts(col, expected), np.histogram(col, bins=expected)[0]
            )
    doc, _ = stats.finish()
    assert len(doc["q01"]) == 3


def test_openpi_native_report_marks_estimator(tmp_path):
    stats, report = calculate(build(tmp_path), P, estimator="openpi-native")
    assert report["estimator"] == "openpi-native"
    assert set(stats["norm_stats"]) == {"actions", "state"}


def test_mix_local_and_public_in_one_pass(monkeypatch, tmp_path, capsys):
    build(tmp_path)
    name = "pi0_aloha_sim"
    local = tmp_path / "stats.json"
    local.write_text(json.dumps(_asset(32)))
    monkeypatch.setattr(
        "normprobe.cli.fetch", lambda key: (_asset(32), {"bytes": 831, "name": key})
    )
    dst = tmp_path / "inspection.json"
    args = [
        str(tmp_path),
        "--profile",
        "custom",
        "--horizon",
        "3",
        "--batch-size",
        "2",
        "--delta",
        "none",
        "--normalization",
        "zscore",
        "--checkpoint",
        name,
        "--inspect",
        str(local),
        "--report",
        str(dst),
    ]
    assert main(args) == 0
    d = json.loads(dst.read_text())
    assert d["assets"]["openpi://" + name] == d["assets"][str(local)]
    assert d["checkpoints"]["openpi://" + name]["bytes"] == 831
    assert "831 bytes" in capsys.readouterr().out
