from dataclasses import dataclass

import numpy as np
import pandas as pd


PCTR_EDGES = (0.02, 0.04, 0.07, 0.1, 0.15, 0.22, 0.35, 0.55)
PCTR_BINS = len(PCTR_EDGES) + 2  # The last bin is reserved for missing pctr.
PRIOR_GAIN = 1.0
MAX_LOG_LIFT = np.log(4.0)
DTYPES = {"item_id": "str", "day": np.int16, "category": np.float32,
          "pctr": np.float32, "target": np.int8}


def item_keys(items):
    if items.isna().any() or items.eq("").any():
        raise ValueError("Missing item_id in history")
    return pd.util.hash_pandas_object(items, index=False).to_numpy()


@dataclass(frozen=True)
class ItemHistory:
    last_day: int
    keys: np.ndarray
    lifts: np.ndarray

    def score(self, frame):
        day = frame["day"].to_numpy()
        if not np.isfinite(day).all() or (day < self.last_day + 2).any():
            raise ValueError("Item history requires a full day between source and scoring days")
        result = np.zeros(len(frame), dtype=np.float32)
        if self.keys.size:
            keys = item_keys(frame["item_id"])
            positions = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
            known = self.keys[positions] == keys
            result[known] = self.lifts[positions[known]]
        return result


def fit_history(data_dir, last_day):
    parts = []
    with pd.read_csv(data_dir / "train.csv.gz", dtype=DTYPES, usecols=list(DTYPES), chunksize=120_000) as reader:
        for chunk in reader:
            eligible = chunk.loc[chunk["day"] <= last_day]
            if eligible.empty:
                continue
            pctr = eligible["pctr"].to_numpy()
            bins = np.searchsorted(PCTR_EDGES, pctr)
            bins[~np.isfinite(pctr)] = PCTR_BINS - 1
            parts.append((item_keys(eligible["item_id"]), bins.astype(np.uint8),
                          eligible["category"].to_numpy(), eligible["target"].to_numpy()))
    if not parts:
        return ItemHistory(last_day, np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.float32))
    keys, bins, categories, target = (np.concatenate(columns) for columns in zip(*parts))
    del parts
    if not np.isin(target, (0, 1, 3)).all():
        raise ValueError("Unexpected target in eligible item history")

    # Calibrate past expected gain by pctr and category using only eligible rows.
    # Category/pctr cells borrow strength from the overall rate in their pctr bin.
    base = (np.bincount(bins, weights=target, minlength=PCTR_BINS) + 100 * target.mean()) / (
        np.bincount(bins, minlength=PCTR_BINS) + 100
    )
    _, category = np.unique(categories, return_inverse=True)
    cells = category * PCTR_BINS + bins
    num_cells = (int(category.max()) + 1) * PCTR_BINS
    expected_rate = (np.bincount(cells, weights=target, minlength=num_cells) + 150 * np.tile(base, num_cells // PCTR_BINS)) / (
        np.bincount(cells, minlength=num_cells) + 150
    )

    order = np.argsort(keys)
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    observed = np.add.reduceat(target[order], starts)
    expected = np.add.reduceat(expected_rate[cells[order]], starts)
    lift = np.log((PRIOR_GAIN + observed) / (PRIOR_GAIN + expected))
    return ItemHistory(last_day, sorted_keys[starts], np.clip(lift, -MAX_LOG_LIFT, MAX_LOG_LIFT).astype(np.float32))
