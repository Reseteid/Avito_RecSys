import hashlib
import json
import os
from pathlib import Path

import numpy as np

import rerank
import rerank_eval
from advanced_features import WORK
from features import ROOT, save_json


TRIALS = {
    "xe_small": dict(features="context", model="lgb", loss="rank_xendcg", rounds=(80, 160, 280),
                     num_leaves=15, min_data_in_leaf=140, learning_rate=0.065),
    "xe_wide": dict(features="context", model="lgb", loss="rank_xendcg", rounds=(80, 160, 280),
                    num_leaves=63, min_data_in_leaf=100, feature_fraction=0.82),
    "lambda_top10": dict(features="context", model="lgb", loss="lambdarank", rounds=(80, 160, 240),
                       num_leaves=31, lambdarank_truncation_level=10),
    "utility_context": dict(features="context", model="lgb", loss="regression", rounds=(80, 160, 240)),
    "yeti_context": dict(features="context", model="cat", rounds=(80, 160, 240)),
    "deep_context": dict(features="context", model="deep", rounds=(2, 4, 8)),
    "attention_context": dict(features="context", model="attention", rounds=(3, 6, 9),
                              objective="listwise", width=48, lr=0.001),
    "hybrid_context": dict(features="context", model="attention", rounds=(3, 6, 9),
                           objective="hybrid", width=64, lr=0.0015),
    "xe_distance": dict(features="distance", model="lgb", loss="rank_xendcg", rounds=(80, 160, 280),
                        num_leaves=15, min_data_in_leaf=140, learning_rate=0.065),
    "deep_distance": dict(features="distance", model="deep", rounds=(2, 4, 8)),
    "attention_distance": dict(features="distance", model="attention", rounds=(3, 6, 9),
                               objective="listwise", width=48, lr=0.001),
}


def describe(name, train, evaluation, day, last_day, rounds):
    from importlib.metadata import version

    spec = TRIALS[name]
    key = {
        "name": name, "config": spec, "train_cache": train[0].name, "score_cache": evaluation[0].name,
        "day": day, "last_day": last_day, "rounds": list(rounds), "numpy": np.__version__,
        "versions": {package: version(package) for package in ("torch", "lightgbm", "catboost")},
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode())
    sources = [Path(__file__), ROOT / "run.py", ROOT / "rerank.py", ROOT / "rerank_eval.py"]
    if spec["model"] in ("deep", "attention"):
        sources.append(ROOT / ("neural_ranker.py" if spec["model"] == "deep" else "slate_ranker.py"))
    for path in sources:
        digest.update(path.read_bytes())
    return WORK / "models" / f"{name}-{day}-{digest.hexdigest()[:10]}", key


def fit_lgb(spec, cache, manifest, last_day, rounds, destination):
    import lightgbm as lgb

    columns, feature_names = rerank.first.select_columns(manifest["names"], {"exclude": rerank.NO_RECENCY})
    location_idx = feature_names.index("location_id")
    levels_path = destination / "locations.npy"
    model_path = destination / "model.txt"
    if model_path.exists():
        return rerank.first.FittedModel(
            lgb.Booster(model_file=str(model_path)), columns, location_idx, np.load(levels_path)
        )
    objective = spec["loss"]
    target_kind = "regression" if objective == "regression" else "lambdarank"
    matrix, target, sizes = rerank.first.training_data(cache, manifest, columns, last_day, target_kind)
    levels = np.unique(matrix[:, location_idx])
    levels = levels[np.isfinite(levels)]
    rerank.first.encode_locations(matrix, location_idx, levels)
    params = dict(rerank.first.PARAMS, objective=objective)
    unsupported = {"features", "model", "loss", "rounds"}
    params.update({k: v for k, v in spec.items() if k not in unsupported})
    kwargs = {"group": sizes} if objective != "regression" else {}
    if objective == "lambdarank":
        params["label_gain"] = [0, 1, 3]
    dataset = lgb.Dataset(matrix, target, feature_name=feature_names, categorical_feature=["category", "location_id"],
                          **kwargs)
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    rerank.save_npy(levels_path, levels)
    booster.save_model(str(model_path.with_suffix(".tmp")))
    os.replace(model_path.with_suffix(".tmp"), model_path)
    return rerank.first.FittedModel(booster, columns, location_idx, levels)


def predict_attention(spec, train, evaluation, day, last_day, rounds, destination):
    from slate_ranker import fit_slate_ranker, load_slate_ranker

    columns, feature_names = rerank.first.select_columns(
        train[1]["names"], {"exclude": rerank.NO_RECENCY | {"category", "location_id"}}
    )
    if (destination / "fit.json").exists():
        model = load_slate_ranker(destination)
    else:
        matrix, labels, sizes = rerank.first.training_data(*train, columns, last_day, "lambdarank")
        target = np.where(labels == 2, 3, labels)
        options = {k: spec[k] for k in ("objective", "width", "lr")}
        model = fit_slate_ranker(matrix, target, sizes, max(rounds), destination, **options)
        save_json(destination / "fit.json", {"rounds": max(rounds), "features": feature_names, "train_day": last_day})
        del matrix, target, labels, sizes
    cache, manifest = evaluation
    predictions = [[] for _ in rounds]
    for shard in manifest["shards"]:
        with np.load(cache / shard["part"]) as data:
            sizes = data["sizes"]
            keep = np.ones(len(sizes), dtype=bool) if day is None else data["day"] == day
            if not keep.any():
                continue
            matrix = data["x"][np.ix_(np.repeat(keep, sizes), columns)]
            for parts, epoch in zip(predictions, rounds, strict=True):
                parts.append(model.predict(matrix, sizes[keep], epoch))
    return np.stack([np.concatenate(parts) for parts in predictions])


def get_predictions(name, train, evaluation, day, last_day, rounds):
    directory, protocol = describe(name, train, evaluation, day, last_day, rounds)
    result = directory / "predictions.npy"
    if result.is_file():
        values = np.load(result)
        if values.ndim != 2 or len(values) != len(rounds) or not np.isfinite(values).all():
            raise ValueError(f"Bad prediction checkpoint {result}")
        return values, directory
    if train[1]["names"] != evaluation[1]["names"]:
        raise ValueError("Train and evaluation feature layout differ")
    save_json(directory / "protocol.json", protocol)
    spec = TRIALS[name]
    print(f"{name}: train through {last_day}, evaluation {day}, checkpoints {rounds}", flush=True)
    if spec["model"] == "lgb":
        model = fit_lgb(spec, *train, last_day, max(rounds), directory)
        predictions = rerank.predict(*evaluation, day, rounds, model)
    elif spec["model"] == "cat":
        model = rerank_eval.fitted_tabular(*train, "yeti_ir", last_day, max(rounds), directory)
        predictions = rerank.predict(*evaluation, day, rounds, model)
    elif spec["model"] == "deep":
        predictions = rerank_eval.predict_neural(train, evaluation, day, last_day, rounds, directory)
    else:
        predictions = predict_attention(spec, train, evaluation, day, last_day, rounds, directory)
    if predictions.ndim != 2 or len(predictions) != len(rounds) or not np.isfinite(predictions).all():
        raise ValueError("Model produced invalid scores")
    rerank.save_npy(result, predictions)
    return predictions, directory
