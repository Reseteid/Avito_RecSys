import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import run as first
from features import ARTIFACTS, DATA, ROOT, open_cache, save_json, search_chunks, validate_groups
from metric import DISCOUNT_PREFIX


WORK = ARTIFACTS / "reranking"
NO_RECENCY = first.CONFIGS["utility_no_recency"]["exclude"]
ROUNDS = (60, 120, 240)
CONFIGS = {
    "logloss_base": ("cross_entropy", False),
    "xendcg_base": ("rank_xendcg", False),
    "yeti_base": ("yeti", False),
    "utility_ir": ("regression", True),
    "logloss_ir": ("cross_entropy", True),
    "xendcg_ir": ("rank_xendcg", True),
    "yeti_ir": ("yeti", True),
    "actions_ir": ("actions", True),
}
YETI = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=5"


def save_npy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, array)
    os.replace(path.with_suffix(".tmp"), path)


def context_features(frame, sizes):
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    groups = np.repeat(np.arange(len(sizes)), sizes)
    pctr = frame["pctr"].fillna(-1).to_numpy()
    ordered = np.lexsort((-pctr, groups))
    threshold = np.repeat(pctr[ordered[starts + np.minimum(sizes, 10) - 1]], sizes)
    price = frame["price"].where(frame["price"] >= 0)
    logged = np.log1p(price).groupby(groups, sort=False)
    median = logged.transform("median")
    iqr = (logged.quantile(0.75) - logged.quantile(0.25)).to_numpy()[groups]
    return {
        "pctr_from_tenth": pctr - threshold,
        "pctr_tenth": threshold,
        "price_log_from_median": np.log1p(price) - median,
        "price_log_iqr": iqr,
        "price_robust_z": (np.log1p(price) - median) / np.maximum(iqr, 0.1),
    }


def augmented_cache(split, base, manifest, prepare=False):
    from ir_features import ir_features

    signature = hashlib.sha256()
    for source in [ROOT / "ir_features.py", Path(__file__)]:
        signature.update(source.read_bytes())
    destination = WORK / "cache" / (base.name + "-" + signature.hexdigest()[:10])
    index = destination / "manifest.json"
    if index.exists():
        return destination, json.loads(index.read_text(encoding="utf-8"))
    if not prepare:
        raise ValueError("Run python rerank.py prepare first")
    destination.mkdir(parents=True, exist_ok=True)
    names_path = destination / "names.json"
    names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else None
    raw_chunks = search_chunks(DATA / f"{split}.csv.gz", split == "train")
    previous_search = None
    for number, (frame, shard) in enumerate(zip(raw_chunks, manifest["shards"], strict=True)):
        _, sizes = validate_groups(frame, previous_search)
        previous_search = frame["search_id"].iloc[-1]
        if len(frame) != shard["rows"] or previous_search != shard["end"]:
            raise ValueError("Base and augmented feature shards are out of alignment")
        path = destination / shard["part"]
        if path.exists() and names:
            continue
        columns = {**ir_features(frame, sizes), **context_features(frame, sizes)}
        with np.load(base / shard["part"]) as source:
            static = dict(source)
        if not np.array_equal(sizes, static["sizes"]):
            raise ValueError("Search sizes differ from the base cache")
        new_names = [*manifest["names"], *columns]
        if names and names != new_names:
            raise ValueError("Inconsistent IR feature layout")
        if names is None:
            names = new_names
            save_json(names_path, names)
        extra = np.column_stack(list(columns.values())).astype(np.float32, copy=False)
        if np.isinf(extra).any():
            raise ValueError("Infinite IR feature")
        static["x"] = np.column_stack([static["x"], extra])
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, **static)
        os.replace(path.with_suffix(".tmp"), path)
        if number % 10 == 0:
            print(f"{split}: {number + 1} augmented shards ready", flush=True)
    result = {**manifest, "names": names}
    save_json(index, result)
    return destination, result


class CatBooster:
    def __init__(self, feature_names):
        from catboost import CatBoostRanker

        self.booster = CatBoostRanker()
        self.categorical = [feature_names.index(col) for col in ("category", "location_id")]
        self.numeric = [i for i in range(len(feature_names)) if i not in self.categorical]

    def pool(self, matrix, **kwargs):
        from catboost import FeaturesData, Pool

        codes = np.nan_to_num(matrix[:, self.categorical], nan=-1).astype(np.int32)
        categories = codes.astype("S16").astype(object)
        values = np.ascontiguousarray(matrix[:, self.numeric])
        return Pool(FeaturesData(num_feature_data=values, cat_feature_data=categories), **kwargs)

    def fit(self, matrix, target, sizes, rounds):
        self.booster.set_params(iterations=rounds, depth=6, learning_rate=0.07, loss_function=YETI,
                                random_seed=120, thread_count=6, verbose=False, allow_writing_files=False)
        groups = np.repeat(np.arange(len(sizes)), sizes)
        self.booster.fit(self.pool(matrix, label=target, group_id=groups))

    def predict(self, matrix, num_iteration, num_threads):
        return self.booster.predict(self.pool(matrix), ntree_end=num_iteration, thread_count=num_threads)


class ActionBooster:

    def __init__(self, boosters):
        self.boosters = boosters

    def predict(self, matrix, num_iteration, num_threads):
        action, contact = (
            booster.predict(matrix, num_iteration=num_iteration, num_threads=num_threads)
            for booster in self.boosters
        )
        return action + 2 * contact


def fit(cache, manifest, name, last_day, rounds, destination):
    import lightgbm as lgb

    objective, _ = CONFIGS[name]
    columns, feature_names = first.select_columns(manifest["names"], {"exclude": NO_RECENCY})
    location_idx = feature_names.index("location_id")
    tag = destination / "ready.json"
    levels_path = destination / "locations.npy"
    if tag.exists():
        levels = np.load(levels_path)
        if objective == "yeti":
            model = CatBooster(feature_names)
            model.booster.load_model(str(destination / "model.cbm"))
        elif objective == "actions":
            model = ActionBooster([lgb.Booster(model_file=str(destination / f"head{i}.txt")) for i in range(2)])
        else:
            model = lgb.Booster(model_file=str(destination / "model.txt"))
        return first.FittedModel(model, columns, location_idx, levels)

    matrix, label, sizes = first.training_data(cache, manifest, columns, last_day, "lambdarank")
    target = np.where(label == 2, 3, label)
    levels = np.unique(matrix[:, location_idx])
    levels = levels[np.isfinite(levels)]
    first.encode_locations(matrix, location_idx, levels)
    print(f"Fitting {name} up to day {last_day}: {len(sizes):,} searches; {rounds} iterations", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    save_npy(levels_path, levels)
    if objective == "yeti":
        model = CatBooster(feature_names)
        model.fit(matrix, target, sizes, rounds)
        model.booster.save_model(str(destination / "model.cbm"))
    else:
        params = dict(first.PARAMS, objective=objective)
        opts = {"feature_name": feature_names, "categorical_feature": ["category", "location_id"]}
        if objective == "rank_xendcg":
            heads = [label]
            opts["group"] = sizes
        else:
            starts = np.r_[0, np.cumsum(sizes[:-1])]
            actions = np.add.reduceat(target > 0, starts).clip(max=10)
            contacts = np.add.reduceat(target == 3, starts).clip(max=10)
            idcg = DISCOUNT_PREFIX[actions] + 2 * DISCOUNT_PREFIX[contacts]
            inv = np.repeat(1 / idcg, sizes).astype(np.float32)
            heads = [target * inv]
            if objective == "actions":
                params["objective"] = "cross_entropy"
                heads = [(target > 0) * inv, (target == 3) * inv]
        boosters = []
        for i, head in enumerate(heads):
            dataset = lgb.Dataset(matrix, label=head, **opts)
            booster = lgb.train(params, dataset, num_boost_round=rounds)
            booster.free_dataset()
            del dataset
            booster.save_model(str(destination / (f"head{i}.txt" if objective == "actions" else "model.txt")))
            boosters.append(booster)
        model = ActionBooster(boosters) if objective == "actions" else boosters[0]
    save_json(tag, {"last_day": last_day, "rounds": rounds, "name": name, "features": feature_names})
    gc.collect()
    return first.FittedModel(model, columns, location_idx, levels)


def fold_data(base, manifest, day):
    names = ["sizes", "pctr"] + ([] if day is None else ["target"])
    arrays = {name: [] for name in names}
    for shard in manifest["shards"]:
        with np.load(base / shard["part"]) as data:
            sizes = data["sizes"]
            keep = np.ones(len(sizes), dtype=bool) if day is None else data["day"] == day
            rows = np.repeat(keep, sizes)
            for name in names:
                arrays[name].append(data[name][keep if name == "sizes" else rows])
    result = {name: np.concatenate(parts) for name, parts in arrays.items()}
    if not len(result["sizes"]):
        raise ValueError(f"No data for day {day}")
    return result


def predict(cache, manifest, day, rounds, model):
    predictions = [[] for _ in rounds]
    for shard in manifest["shards"]:
        with np.load(cache / shard["part"]) as data:
            sizes = data["sizes"]
            keep = np.ones(len(sizes), dtype=bool) if day is None else data["day"] == day
            if not keep.any():
                continue
            matrix = model.matrix(data["x"][np.repeat(keep, sizes)])
            for items, n in zip(predictions, rounds, strict=True):
                items.append(model.predict(matrix, n))
    return np.stack([np.concatenate(parts) for parts in predictions])


def previous_model(base, manifest, last_day, directory):
    root = first.experiment_dir(ARTIFACTS, base)
    if last_day == 4:
        test, _ = open_cache(DATA, ARTIFACTS, "test")
        cached = root / ("final_" + test.name) / "model.txt"
    elif last_day == 2:
        cached = root / "holdout_day4" / "model.txt"
    else:
        cached = root / f"day{last_day + 2}_utility_no_recency" / "model.txt"
    path = cached if cached.is_file() else directory / "model.txt"
    return first.train(base, manifest, "utility_no_recency", last_day, 120, path)


def history_scores(split, manifest, last_day, day, directory):
    from history_features import fit_history

    destination = directory / "history.npy"
    if destination.exists():
        return np.load(destination)
    history = fit_history(DATA, last_day)
    raw_chunks = search_chunks(DATA / f"{split}.csv.gz", split == "train")
    scores = []
    for frame, shard in zip(raw_chunks, manifest["shards"], strict=True):
        if len(frame) != shard["rows"] or frame["search_id"].iat[-1] != shard["end"]:
            raise ValueError("Historical scores and cached shards are out of alignment")
        rows = frame if day is None else frame[frame["day"] == day]
        if not rows.empty:
            scores.append(history.score(rows))
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise ValueError("Invalid history adjustment")
    save_npy(destination, result)
    return result


def percentile(scores, sizes):
    return first.rank_in_search(scores, np.repeat(np.arange(len(sizes)), sizes))


def combined_score(pieces, sizes, history, weight):
    if len(pieces) == 1 and weight == 0:
        return pieces[0]
    result = np.mean([percentile(scores, sizes) for scores in pieces], axis=0)
    if weight:
        result += weight * history
    return result


def shortlist_ceiling(target, pctr, sizes, limit):
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    group = np.repeat(np.arange(len(sizes)), sizes)
    ordered = np.lexsort((-pctr, group))
    rank = np.arange(len(target)) - np.repeat(starts, sizes)
    allowed = np.zeros(len(target), dtype=bool)
    allowed[ordered] = rank < limit
    kept = np.where(allowed, target, 0)
    actions = np.add.reduceat(kept > 0, starts).clip(max=10)
    contacts = np.add.reduceat(kept == 3, starts).clip(max=10)
    idcg = DISCOUNT_PREFIX[actions] + 2 * DISCOUNT_PREFIX[contacts]
    full_actions = np.add.reduceat(target > 0, starts).clip(max=10)
    full_contacts = np.add.reduceat(target == 3, starts).clip(max=10)
    full = DISCOUNT_PREFIX[full_actions] + 2 * DISCOUNT_PREFIX[full_contacts]
    return {"ceiling": float((idcg[full > 0] / full[full > 0]).mean()),
            "contact_recall": float((kept == 3).sum() / (target == 3).sum())}


def main():
    parser = argparse.ArgumentParser(description='Reproduce the second round of chronological search-ranking experiments.')
    parser.add_argument("stage", choices=("prepare", "base", "dev", "holdout", "final", "all"))
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        for split in ("train", "test"):
            augmented_cache(split, *open_cache(DATA, ARTIFACTS, split), prepare=True)
        if args.stage == "prepare":
            return
    from rerank_eval import evaluate_run

    evaluate_run(args.stage)


if __name__ == "__main__":
    main()
