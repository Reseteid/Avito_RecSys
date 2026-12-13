import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "DS Bootcamp Classic ML + LLM 27w1"
ARTIFACTS = ROOT / "artifacts"
KEY = ["search_id", "item_id"]
NUMERIC = [
    "pctr", "price", "item_age_days", "category", "location_id",
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
USER = set(NUMERIC[5:])
RELATIVE = ["pctr", "price", "item_age_days"]


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def search_chunks(path, training):
    """Keep the last search of each raw chunk until all its rows are read."""
    dtypes = {name: "str" for name in KEY + ["query", "title"]}
    dtypes.update(dict.fromkeys(NUMERIC, np.float32))
    dtypes.update(day=np.int16, pctr=np.float64)
    if training:
        dtypes["target"] = np.int8
    with pd.read_csv(path, dtype=dtypes, chunksize=40_000, float_precision="round_trip") as reader:
        if set(reader.get_chunk(0).columns) != dtypes.keys():
            raise ValueError(f"Unexpected columns in {path}")
        tail = None
        for chunk in reader:
            if tail is not None:
                chunk = pd.concat([tail, chunk], ignore_index=True)
            last_search = chunk["search_id"].iloc[-1]
            cutoff = chunk["search_id"].ne(last_search).to_numpy().nonzero()[0]
            boundary = int(cutoff[-1]) + 1 if len(cutoff) else 0
            tail = chunk.iloc[boundary:].reset_index(drop=True)
            if boundary:
                yield chunk.iloc[:boundary].reset_index(drop=True)
        if tail is not None and len(tail):
            yield tail


def validate_groups(frame, previous_search):
    if frame[KEY].isna().any().any() or frame[KEY].eq("").any().any():
        raise ValueError("Missing candidate key")
    search, item = (frame[key].to_numpy(dtype=object) for key in KEY)
    if previous_search is not None and search[0] <= previous_search:
        raise ValueError("Search crosses a shard boundary or keys are out of order")
    changes = search[1:] != search[:-1]
    if (search[1:] < search[:-1]).any() or ((~changes) & (item[1:] <= item[:-1])).any():
        raise ValueError("Candidate pairs must be unique and lexicographically sorted")
    day = frame["day"].to_numpy()
    category = frame["category"].to_numpy()
    category_changed = (category[1:] != category[:-1]) & (
        np.isfinite(category[1:]) | np.isfinite(category[:-1])
    )
    if ((~changes) & ((day[1:] != day[:-1]) | category_changed)).any():
        raise ValueError("Day or category varies within a search")
    starts = np.r_[0, np.flatnonzero(changes) + 1]
    return starts, np.diff(np.r_[starts, len(frame)]).astype(np.int32)


def make_features(frame, sizes):
    from text_features import text_features

    groups = np.repeat(np.arange(len(sizes)), sizes)
    features = {name: frame[name].to_numpy(dtype=np.float32) for name in NUMERIC}
    features["search_size"] = np.repeat(sizes, sizes)
    for name in RELATIVE:
        values = frame[name].astype(np.float32)
        if name != "pctr":
            values = np.log1p(values.where(values >= 0))
            features[f"log_{name}"] = values
        grouped = values.groupby(groups, sort=False)
        features[f"{name}_rank"] = grouped.rank(pct=True)
        features[f"{name}_mean"] = grouped.transform("mean")
        features[f"{name}_std"] = grouped.transform("std")
        features[f"{name}_from_mean"] = values - features[f"{name}_mean"]
        features[f"{name}_from_max"] = values - grouped.transform("max")
        features[f"{name}_from_min"] = values - grouped.transform("min")
    locations = frame.groupby([groups, "location_id"], dropna=False, sort=False)
    features["same_location_share"] = locations["day"].transform("size") / features["search_size"]
    features["locations_in_search"] = frame["location_id"].groupby(groups, sort=False).transform("nunique")
    for name, values in text_features(frame["query"], frame["title"]).items():
        features[f"text_{name}"] = values
    matrix = np.column_stack(list(features.values())).astype(np.float32, copy=False)
    if np.isinf(matrix).any():
        raise ValueError("Infinite input feature")
    return list(features), matrix


def cache_dir(data_dir, output, split):
    path = data_dir / f"{split}.csv.gz"
    stat = path.stat()
    digest = hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{pd.__version__}".encode())
    for filename in ["features.py", "text_features.py"]:
        digest.update((ROOT / filename).read_bytes())
    return output / "cache" / f"{split}-{digest.hexdigest()[:12]}"


def prepare(data_dir, output, split):
    training = split == "train"
    destination = cache_dir(data_dir, output, split)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"complete": False, "names": [], "shards": []}
    if manifest["complete"]:
        print(f"Using cache {destination}", flush=True)
        return destination

    destination.mkdir(parents=True, exist_ok=True)
    previous_search = None
    for number, frame in enumerate(search_chunks(data_dir / f"{split}.csv.gz", training)):
        starts, sizes = validate_groups(frame, previous_search)
        previous_search = frame["search_id"].iloc[-1]
        part = f"{number:04d}.npz"
        if number < len(manifest["shards"]):
            expected = manifest["shards"][number]
            if expected != {"part": part, "rows": len(frame), "end": previous_search}:
                raise ValueError("Cached shard boundary differs from the input")
            if (destination / part).is_file():
                continue
        names, matrix = make_features(frame, sizes)
        if manifest["names"] and names != manifest["names"]:
            raise ValueError("Feature schema changed during preparation")
        manifest["names"] = names
        pctr = frame["pctr"].to_numpy()
        pctr = np.where(np.isfinite(pctr), pctr, -1.0)
        arrays = {"x": matrix, "pctr": pctr, "sizes": sizes, "day": frame["day"].to_numpy()[starts]}
        if training:
            target = frame["target"].to_numpy()
            if not np.isin(target, (0, 1, 3)).all():
                raise ValueError("Unexpected target")
            arrays["target"] = target
        temporary = destination / (part + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        os.replace(temporary, destination / part)
        if number == len(manifest["shards"]):
            manifest["shards"].append({"part": part, "rows": len(frame), "end": previous_search})
        save_json(manifest_path, manifest)
        if number % 10 == 0:
            print(f"{split}: {number + 1} shards ready", flush=True)
    if not manifest["shards"]:
        raise ValueError(f"Empty {split} data")
    manifest["complete"] = True
    save_json(manifest_path, manifest)
    return destination


def open_cache(data_dir, output, split):
    path = cache_dir(data_dir, output, split)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["complete"]:
        raise ValueError(f"Finish preparing {split} first")
    return path, manifest
