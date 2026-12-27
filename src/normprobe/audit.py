"""Optional empirical quantiles on the actual, ordered OpenPI input vectors."""

import numpy as np


class QuantileAudit:
    """Bound the retained vectors. Process one axis at a time to avoid a second matrix."""

    def __init__(self, limit_mib):
        if type(limit_mib) is not int or limit_mib < 1:
            raise ValueError("Set a positive integer --audit-mib")
        self.limit = limit_mib * 1024**2
        self.retained = 0
        self.chunks = {"state": [], "actions": []}

    def add(self, x, y):
        self.retained += x.nbytes + y.nbytes
        if self.retained > self.limit:
            raise ValueError(
                "Quantile audit buffer exceeded. Increase --audit-mib or disable the quantile audit"
            )
        for key, values in (("state", x), ("actions", y)):
            # A state slice can retain a much larger shard. Own exactly these bytes.
            self.chunks[key].append(values.reshape(-1, values.shape[-1]).copy())

    def compare(self, key, estimated):
        chunks = self.chunks.pop(key)
        exact = []
        for i in range(chunks[0].shape[1]):
            axis = np.concatenate([part[:, i] for part in chunks])
            exact.append(np.quantile(axis, [0.01, 0.99], method="linear", overwrite_input=True))
        out = {"method": "linear"}
        for field, values in zip(("q01", "q99"), np.array(exact).T, strict=True):
            errors = np.abs(values - estimated[field])
            out[field] = {"empirical": values.tolist(), "absolute_error": errors.tolist()}
        return out
