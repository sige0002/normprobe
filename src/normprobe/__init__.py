"""Compare OpenPI normalization with the numerical rows in a LeRobot dataset."""

from .inspect import inspect_assets
from .profiles import PRESETS, Profile
from .reader import Local, Rows, batches
from .remote import Hub
from .stats import Stats

__all__ = ["PRESETS", "Hub", "Local", "Profile", "calculate", "differences", "inspect_assets"]


def calculate(
    source,
    profile,
    *,
    first_files=None,
    workers=4,
    estimator="openpi",
    progress=None,
    audit_quantiles=False,
    audit_mib=256,
):
    """Return (OpenPI document, audit), preserving the original batch order."""
    from dataclasses import asdict

    import numpy as np

    from .audit import QuantileAudit

    audit = QuantileAudit(audit_mib) if audit_quantiles else None
    rows = Rows(source, profile, first_files, workers, progress)
    state, actions = Stats(estimator), Stats(estimator)
    padded = 0
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for x, y, n in batches(rows, profile):
            state.update(x)
            actions.update(y)
            if audit is not None:
                audit.add(x, y)
            padded += n
        s, ds = state.finish()
        a, da = actions.finish()
    if audit is not None:
        ds["quantile_audit"] = audit.compare("state", s)
        da["quantile_audit"] = audit.compare("actions", a)
    report = {
        "profile": asdict(profile),
        "estimator": estimator,
        "commit": getattr(source, "sha", None),
        "dataset_version": rows.info["codebase_version"],
        "files": len(rows.files),
        "partial": rows.partial,
        "frames": rows.total,
        "episodes": rows.episodes,
        "episodes_without_anchors": list(range(rows.last_anchor_episode + 1, rows.episodes)),
        "discarded_anchors": rows.total - state.count,
        "padded_actions": padded,
        "state": ds,
        "actions": da,
        "read": source.report(),
    }
    return {"norm_stats": {"state": s, "actions": a}}, report


def differences(expected, actual, *, atol=1e-6):
    """List differing coordinates with an absolute tolerance in the original units."""
    import numpy as np

    if not np.isfinite(atol) or atol < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    for doc in (expected, actual):
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("norm_stats"), dict)
            or set(doc["norm_stats"]) != {"state", "actions"}
        ):
            raise ValueError("Expected an OpenPI norm_stats object with state and actions")
        for name, params in doc["norm_stats"].items():
            if not isinstance(params, dict) or set(params) != {"mean", "std", "q01", "q99"}:
                raise ValueError(f"Expected mean, std, q01 and q99 for {name}")
            lengths = set()
            for values in params.values():
                if not isinstance(values, list) or not all(
                    type(v) in (float, int) for v in values
                ):
                    raise ValueError(f"Expected a numeric vector for {name}")
                lengths.add(len(values))
            if (
                len(lengths) != 1
                or min(params["std"], default=-1) < 0
                or any(x > y for x, y in zip(params["q01"], params["q99"], strict=True))
            ):
                raise ValueError(
                    f"Invalid widths, standard deviations or quantile order for {name}"
                )
    rows = []
    for name in ("state", "actions"):
        for key in ("mean", "std", "q01", "q99"):
            x, y = [np.asarray(d["norm_stats"][name][key]) for d in (expected, actual)]
            if (
                x.ndim != 1
                or not len(x)
                or x.shape != y.shape
                or any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (x, y))
            ):
                raise ValueError(f"Invalid {name}.{key} or dimension mismatch")
            x, y = x.astype(float), y.astype(float)
            for j in np.flatnonzero(np.abs(x - y) > atol):
                rows.append(
                    {
                        "field": f"{name}.{key}[{j}]",
                        "computed": float(x[j]),
                        "file": float(y[j]),
                    }
                )
    return rows
