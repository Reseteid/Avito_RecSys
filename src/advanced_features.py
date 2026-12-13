import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import rerank
from features import ARTIFACTS, DATA, ROOT, open_cache, save_json, search_chunks, validate_groups


WORK = ARTIFACTS / "advanced"


def _price_density(price, sizes):
    near = np.full(len(price), np.nan, dtype=np.float32)
    nearest = np.full(len(price), np.nan, dtype=np.float32)
    start = 0
    for size in sizes:
        end = start + size
        values = price[start:end]
        known = np.flatnonzero(np.isfinite(values))
        ordered = known[np.argsort(values[known], kind="stable")]
        sorted_price = values[ordered]
        if len(ordered):
            radius = np.log(1.15)
            high = np.searchsorted(sorted_price, sorted_price + radius, side="right")
            low = np.searchsorted(sorted_price, sorted_price - radius)
            near[start + ordered] = (high - low - 1) / max(1, size - 1)
            gaps = np.diff(sorted_price)
            if len(gaps):
                nearest[start + ordered] = np.minimum(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
        start = end
    return near, nearest


def context(frame, sizes, bm25, lexical_coverage):
    group = np.repeat(np.arange(len(sizes)), sizes)
    locations = frame["location_id"]
    price = np.log1p(frame["price"].where(frame["price"] >= 0))
    age = np.log1p(frame["item_age_days"].where(frame["item_age_days"] >= 0))
    pctr = frame["pctr"]
    logits = np.log(pctr.clip(1e-5, 1 - 1e-5) / (1 - pctr.clip(1e-5, 1 - 1e-5)))
    pctr_group = logits.groupby(group, sort=False)
    lexical = pd.Series(bm25)
    lex_group = lexical.groupby(group, sort=False)
    lex_rank = lex_group.rank(method="average", pct=True)
    lex_near = lexical.gt(0) & lexical.ge(0.8 * lex_group.transform("max"))
    lex_fraction = pd.Series(lexical_coverage >= 0.8).groupby(group, sort=False).transform("mean")
    likely = pctr.groupby(group, sort=False).rank(method="min", pct=True) >= 0.75
    loc_group = [group, locations]
    title = frame["title"].astype("string").str.normalize("NFKC").str.casefold()
    title = title.str.replace(r"\[скрыто\]|[^\w]+", " ", regex=True).str.strip()
    title_group = title.groupby([group, title], dropna=True, sort=False)
    price_density, price_nearest = _price_density(price.to_numpy(), sizes)
    visits = frame["user_views_7d"].clip(lower=0)
    item_views = frame["user_item_views_7d"].clip(lower=0)
    cat_views = frame["user_logcat_views_7d"].clip(lower=0)
    item_clock = frame["user_item_hours_since_view"]
    cat_clock = frame["user_logcat_hours_since_view"]
    min_item_clock = item_clock.groupby(group, sort=False).transform("min")
    min_cat_clock = cat_clock.groupby(group, sort=False).transform("min")
    return {
        "context_pctr_group_share": pctr / pctr.groupby(group, sort=False).transform("sum").replace(0, np.nan),
        "context_pctr_logit_diff": logits - pctr_group.transform("mean"),
        "context_pctr_logit_gap": logits - pctr_group.transform("max"),
        "context_pctr_logit_spread": pctr_group.transform("std"),
        "context_lex_rank": lex_rank,
        "context_lex_gap": lexical - lex_group.transform("max"),
        "context_lex_support": lex_fraction,
        "context_lex_price": price - price.where(lex_near).groupby(group, sort=False).transform("median"),
        "context_lex_age": age - age.where(lex_near).groupby(group, sort=False).transform("median"),
        "context_pctr_price": price - price.where(likely).groupby(group, sort=False).transform("median"),
        "context_pctr_age": age - age.where(likely).groupby(group, sort=False).transform("median"),
        "context_price_density": price_density,
        "context_price_nearest": price_nearest,
        "context_location_pctr": pctr - pctr.groupby(loc_group, sort=False).transform("mean"),
        "context_location_price": price - price.groupby(loc_group, sort=False).transform("median"),
        "context_location_lexical": lexical - lexical.groupby(loc_group, sort=False).transform("mean"),
        "context_title_duplicates": title_group.transform("size"),
        "context_title_pctr": pctr - pctr.groupby([group, title], sort=False).transform("max"),
        "context_title_price": price - price.groupby([group, title], sort=False).transform("min"),
        "context_item_view_share": item_views / visits.replace(0, np.nan),
        "context_item_view_cat_share": item_views / cat_views.replace(0, np.nan),
        "context_item_recency_diff": item_clock - min_item_clock,
        "context_category_recency_diff": cat_clock - min_cat_clock,
        "context_item_recency_vs_category": item_clock - cat_clock,
        "context_price_vs_search": frame["price_vs_user_logcat_median_7d"]
        - frame["price_vs_user_logcat_median_7d"].groupby(group, sort=False).transform("median"),
        "context_top_pctr_item_views": item_views.where(likely).groupby(group, sort=False).transform("max"),
    }


def cache(kind, split, prepare=False):
    if kind == "context":
        origin, manifest = rerank.augmented_cache(split, *open_cache(DATA, ARTIFACTS, split))
        source_files = [Path(__file__)]
        metadata = {}
    elif kind == "distance":
        from embedding_features import encoder_identity

        origin, manifest = cache("context", split)
        source_files = [Path(__file__), ROOT / "distance_features.py"]
        metadata = encoder_identity()
    else:
        raise ValueError(f"Unknown feature set {kind}")
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for path in source_files:
        digest.update(path.read_bytes())
    destination = WORK / "cache" / f"{kind}-{origin.name}-{digest.hexdigest()[:10]}"
    index = destination / "manifest.json"
    if index.exists():
        return destination, json.loads(index.read_text(encoding="utf-8"))
    if not prepare:
        raise ValueError(f"Prepare the {kind} features for {split} first")

    destination.mkdir(parents=True, exist_ok=True)
    schema = destination / "columns.json"
    columns = json.loads(schema.read_text(encoding="utf-8")) if schema.exists() else None
    encoder = None
    raw = search_chunks(DATA / f"{split}.csv.gz", split == "train")
    prev = None
    for number, (frame, shard) in enumerate(zip(raw, manifest["shards"], strict=True)):
        _, sizes = validate_groups(frame, prev)
        prev = frame["search_id"].iat[-1]
        if len(frame) != shard["rows"] or prev != shard["end"]:
            raise ValueError("New feature shard does not match the reference search rows")
        output = destination / shard["part"]
        if output.is_file() and columns is not None:
            continue
        with np.load(origin / shard["part"]) as data:
            values = dict(data)
        if not np.array_equal(sizes, values["sizes"]):
            raise ValueError("Search group sizes differ")
        matrix = values["x"]
        if kind == "context":
            bm25, coverage = (matrix[:, manifest["names"].index(n)]
                              for n in ("ir_bm25", "text_text_query_coverage"))
            added = context(frame, sizes, bm25, coverage)
        else:
            if encoder is None:
                from distance_features import DistanceEncoder
                from embedding_features import ENCODER

                encoder = DistanceEncoder(ENCODER)
            added = encoder.features(frame["query"], frame["title"], sizes)
        names = list(added)
        if columns is None:
            columns = names
            save_json(schema, columns)
        elif columns != names:
            raise ValueError("New feature order changed during cache preparation")
        extras = np.column_stack(list(added.values())).astype(np.float32, copy=False)
        if len(extras) != len(matrix) or np.isinf(extras).any():
            raise ValueError("New features require aligned rows and finite or missing values")
        values["x"] = np.column_stack((matrix, extras))
        temporary = output.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez(file, **values)
        os.replace(temporary, output)
        if number % 10 == 0:
            print(f"{kind}, {split}: {number + 1} shards ready", flush=True)
    result = {**manifest, "names": [*manifest["names"], *columns], "encoder": metadata or None}
    save_json(index, result)
    return destination, result
