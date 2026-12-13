import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from features import ARTIFACTS, DATA, USER, open_cache, prepare, save_json
from metric import ndcg_per_search


ROOT = Path(__file__).resolve().parent
INSTALL_TARGET = ROOT / ".deps-local"
if INSTALL_TARGET.is_dir():
    sys.path.insert(0, str(INSTALL_TARGET))

CONFIGS = {
    "rank_full": {"objective": "lambdarank", "exclude": set()},
    "utility_full": {"objective": "regression", "exclude": set()},
    "utility_no_text": {"objective": "regression", "exclude": {"text"}},
    "utility_no_history": {"objective": "regression", "exclude": USER},
    "utility_no_recency": {
        "objective": "regression",
        "exclude": {"user_item_hours_since_view", "user_logcat_hours_since_view"},
    },
}
DEV_DAYS = (2, 3)
HOLDOUT_DAY = 4
ROUNDS = (60, 120, 240)
PCTR_WEIGHTS = (0.0, 0.25, 0.5, 0.75)
PARAMS = {
    "metric": "None",
    "learning_rate": 0.045,
    "num_leaves": 31,
    "min_data_in_leaf": 110,
    "max_bin": 95,
    "feature_fraction": 0.9,
    "lambda_l2": 1.5,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 6,
    "seed": 120,
    "histogram_pool_size": 96,
}


def select_columns(names, config):
    exclude = config["exclude"]
    indices = [i for i, name in enumerate(names) if name not in exclude
               and not ("text" in exclude and name.startswith("text_"))]
    return np.array(indices), [names[i] for i in indices]


def encode_locations(matrix, column, levels):
    raw = matrix[:, column]
    codes = np.searchsorted(levels, raw)
    known = codes < len(levels)
    known[known] = levels[codes[known]] == raw[known]
    matrix[:, column] = np.where(known, codes, np.nan)


@dataclass
class FittedModel:
    booster: object
    columns: np.ndarray
    location_column: int
    levels: np.ndarray

    def matrix(self, raw):
        matrix = raw[:, self.columns]
        encode_locations(matrix, self.location_column, self.levels)
        return matrix

    def predict(self, matrix, rounds):
        return self.booster.predict(matrix, num_iteration=rounds, num_threads=PARAMS["num_threads"])


def training_data(path, manifest, columns, last_day, objective):
    entries, groups, labels = [], [], []
    for shard in manifest["shards"]:
        part = path / shard["part"]
        with np.load(part) as data:
            sizes, target = data["sizes"], data["target"]
            starts = np.r_[0, np.cumsum(sizes[:-1])]
            best = np.maximum.reduceat(target, starts)
            worst = np.minimum.reduceat(target, starts)
            include = (data["day"] <= last_day) & (best > worst)
            rows = np.repeat(include, sizes)
            if not rows.any():
                continue
            entries.append((part, rows))
            groups.append(sizes[include])
            labels.append(target[rows])
    if not groups:
        raise ValueError(f"No training groups through day {last_day}")
    sizes, target = np.concatenate(groups), np.concatenate(labels)
    matrix = np.empty((len(target), len(columns)), dtype=np.float32)
    pos = 0
    for part, rows in entries:
        with np.load(part) as data:
            end = pos + int(rows.sum())
            matrix[pos:end] = data["x"][np.ix_(rows, columns)]
            pos = end
    if pos != len(target):
        raise ValueError("Training feature/label alignment broke")
    if objective == "lambdarank":
        label = np.where(target == 3, 2, target)
    else:
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        contacts = np.add.reduceat(target == 3, starts)
        opens = np.add.reduceat(target == 1, starts)
        discount = 1.0 / np.log2(np.arange(2, 12))
        discounts = np.r_[0.0, np.cumsum(discount)]
        idcg = 2 * discounts[np.minimum(contacts, 10)] + discounts[np.minimum(contacts + opens, 10)]
        label = target / np.repeat(idcg, sizes)
    return matrix, label, sizes


def train(path, manifest, name, last_day, rounds, model_path):
    import lightgbm as lgb

    config = CONFIGS[name]
    columns, feature_names = select_columns(manifest["names"], config)
    location_column = feature_names.index("location_id")
    levels_path = model_path.with_name("location_levels.npy")
    if model_path.exists():
        return FittedModel(lgb.Booster(model_file=str(model_path)), columns, location_column, np.load(levels_path))
    params = dict(PARAMS, objective=config["objective"])
    matrix, label, sizes = training_data(path, manifest, columns, last_day, params["objective"])
    categorical = ["category", "location_id"]
    levels = np.unique(matrix[:, location_column])
    levels = levels[np.isfinite(levels)]
    encode_locations(matrix, location_column, levels)
    options = {}
    if params["objective"] == "lambdarank":
        params.update(label_gain=[0, 1, 3], lambdarank_truncation_level=15)
        options["group"] = sizes
    print(f"Fitting {name}: day <= {last_day}, {len(label):,} rows, {len(sizes):,} searches, {rounds} rounds", flush=True)
    dataset = lgb.Dataset(matrix, label=label, feature_name=feature_names, categorical_feature=categorical, **options)
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    del dataset, matrix, label, sizes
    gc.collect()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with levels_path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, levels)
    os.replace(levels_path.with_suffix(".tmp"), levels_path)
    temporary = model_path.with_suffix(".tmp")
    booster.save_model(str(temporary))
    os.replace(temporary, model_path)
    return FittedModel(booster, columns, location_column, levels)


def rank_in_search(scores, groups):
    return pd.Series(scores).groupby(groups, sort=False).rank(method="average", pct=True).to_numpy()


def combine_scores(scores, pctr, sizes, weight):
    if weight == 0:
        return scores
    groups = np.repeat(np.arange(len(sizes)), sizes)
    return (1 - weight) * rank_in_search(scores, groups) + weight * rank_in_search(pctr, groups)


def score_key(rounds, weight):
    return f"{rounds}@{weight:g}"


def evaluate(path, manifest, day, settings=(), model=None, diagnostics=False):
    all_results = {name: [] for name in ("constant", "pctr", *(score_key(*s) for s in settings))}
    action_results = {action: {"pctr": [], "selected": []} for action in (1, 3)}
    if diagnostics and len(settings) > 1:
        raise ValueError("Action diagnostics require a single fixed model setting")
    for shard in manifest["shards"]:
        with np.load(path / shard["part"]) as data:
            sizes = data["sizes"]
            include = data["day"] == day
            if not include.any():
                continue
            rows = np.repeat(include, sizes)
            sizes, target, pctr = sizes[include], data["target"][rows], data["pctr"][rows]
            all_results["constant"].append(ndcg_per_search(target, np.zeros(len(target)), sizes))
            all_results["pctr"].append(ndcg_per_search(target, pctr, sizes))
            if settings:
                matrix = model.matrix(data["x"][rows])
                for rounds in sorted({s[0] for s in settings}):
                    raw = model.predict(matrix, rounds)
                    for n, weight in settings:
                        if n != rounds:
                            continue
                        scores = combine_scores(raw, pctr, sizes, weight)
                        all_results[score_key(n, weight)].append(ndcg_per_search(target, scores, sizes))
            if diagnostics:
                for action, results in action_results.items():
                    labels = np.where(target == action, action, 0)
                    results["pctr"].append(ndcg_per_search(labels, pctr, sizes))
                    results["selected"].append(ndcg_per_search(labels, scores if settings else pctr, sizes))
    if not all_results["pctr"]:
        raise ValueError(f"Day {day} is absent from evaluation cache")
    combined = {str(name): np.concatenate(parts) for name, parts in all_results.items()}
    report = {"day": day, "searches": len(combined["pctr"]),
              "active_searches": int(np.isfinite(combined["pctr"]).sum()),
              "ndcg": {name: float(np.nanmean(values)) for name, values in combined.items()}}
    if diagnostics:
        for action, action_name in [(1, "card_open"), (3, "contact")]:
            action_scores = {name: np.concatenate(parts) for name, parts in action_results[action].items()}
            report[action_name + "_searches"] = int(np.isfinite(action_scores["pctr"]).sum())
            report[action_name + "_ndcg"] = {
                name: float(np.nanmean(values)) if np.isfinite(values).any() else None
                for name, values in action_scores.items()
            }
    return report


def experiment_dir(output, train_cache):
    import lightgbm as lgb
    import metric

    digest = hashlib.sha256(f"{train_cache.name}|{lgb.__version__}|{np.__version__}".encode())
    for source in [Path(__file__), Path(metric.__file__)]:
        digest.update(source.read_bytes())
    return output / "experiments" / digest.hexdigest()[:12]


def validate_models(path, manifest, experiments):
    dev_results = []
    settings = [(n, weight) for n in ROUNDS for weight in PCTR_WEIGHTS]
    for day in DEV_DAYS:
        for name in CONFIGS:
            run = experiments / f"day{day}_{name}"
            report_path = run / "metrics.json"
            if report_path.exists():
                result = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                model = train(path, manifest, name, day - 2, max(ROUNDS), run / "model.txt")
                result = evaluate(path, manifest, day, settings, model)
                result.update(model=name, train_through=day - 2)
                save_json(report_path, result)
            dev_results.append(result)
            print(json.dumps(result), flush=True)
    baselines = [result for result in dev_results if result["model"] == next(iter(CONFIGS))]
    count = sum(result["active_searches"] for result in baselines)
    baseline = sum(result["active_searches"] * result["ndcg"]["pctr"] for result in baselines) / count
    scores = [{"name": "pctr", "rounds": 0, "pctr_weight": 1.0, "dev_ndcg": baseline}]
    for name in CONFIGS:
        model_results = [result for result in dev_results if result["model"] == name]
        for n, weight in settings:
            key = score_key(n, weight)
            mean = sum(result["active_searches"] * result["ndcg"][key] for result in model_results) / count
            scores.append({"name": name, "rounds": n, "pctr_weight": weight, "dev_ndcg": mean})
    scores.sort(key=lambda result: -result["dev_ndcg"])
    selection = scores[0]
    save_json(experiments / "selection.json", {"selected": selection, "candidates": scores, "dev": dev_results})
    return selection


def holdout(path, manifest, experiments, selection):
    run = experiments / f"holdout_day{HOLDOUT_DAY}"
    report_path = run / "metrics.json"
    if report_path.exists():
        result = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        name, rounds, weight = selection["name"], selection["rounds"], selection["pctr_weight"]
        if name == "pctr":
            result = evaluate(path, manifest, HOLDOUT_DAY, diagnostics=True)
        else:
            model = train(path, manifest, name, HOLDOUT_DAY - 2, rounds, run / "model.txt")
            result = evaluate(path, manifest, HOLDOUT_DAY, [(rounds, weight)], model, diagnostics=True)
        result.update(model=name, rounds=rounds, pctr_weight=weight, train_through=HOLDOUT_DAY - 2)
        save_json(report_path, result)
    print("Holdout " + json.dumps(result), flush=True)
    return result


def infer(train_cache, train_manifest, test_cache, test_manifest, experiments, selection):
    run = experiments / ("final_" + test_cache.name)
    test_days = []
    for shard in test_manifest["shards"]:
        with np.load(test_cache / shard["part"]) as data:
            test_days.append(int(data["day"].min()))
    first_test_day = min(test_days)
    if train_manifest["names"] != test_manifest["names"]:
        raise ValueError("Train and test feature schemas differ")
    name, rounds, weight = selection["name"], selection["rounds"], selection["pctr_weight"]
    scores_path = run / "scores.npy"
    if not scores_path.exists():
        run.mkdir(parents=True, exist_ok=True)
        model = None if name == "pctr" else train(
            train_cache, train_manifest, name, first_test_day - 2, rounds, run / "model.txt")
        predictions = []
        for shard in test_manifest["shards"]:
            with np.load(test_cache / shard["part"]) as data:
                pctr = data["pctr"]
                if model is None:
                    predictions.append(pctr)
                else:
                    raw = model.predict(model.matrix(data["x"]), rounds)
                    predictions.append(combine_scores(raw, pctr, data["sizes"], weight))
        scores = np.concatenate(predictions)
        if len(scores) != sum(shard["rows"] for shard in test_manifest["shards"]) or not np.isfinite(scores).all():
            raise ValueError("Test predictions do not match test rows or contain invalid values")
        with (run / "scores.tmp").open("wb") as stream:
            np.save(stream, scores)
        os.replace(run / "scores.tmp", scores_path)
    return run, scores_path


def main():
    parser = argparse.ArgumentParser(description='Prepare features, compare models chronologically, and build the submission.')
    parser.add_argument("stage", choices=("prepare", "baseline", "dev", "holdout", "final", "all"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        for split in ("train", "test"):
            prepare(args.data, args.output, split)
        if args.stage == "prepare":
            return
    train_cache, train_manifest = open_cache(args.data, args.output, "train")
    if args.stage == "baseline":
        reports = [evaluate(train_cache, train_manifest, day, ()) for day in range(HOLDOUT_DAY + 1)]
        save_json(args.output / "baseline.json", reports)
        print(json.dumps(reports, indent=2))
        return
    experiments = experiment_dir(args.output, train_cache)
    if args.stage in ("dev", "all"):
        selected = validate_models(train_cache, train_manifest, experiments)
        print("Selected " + json.dumps(selected), flush=True)
    else:
        selected = json.loads((experiments / "selection.json").read_text(encoding="utf-8"))["selected"]
    if args.stage in ("holdout", "all"):
        holdout(train_cache, train_manifest, experiments, selected)
    if args.stage in ("final", "all"):
        from submission import verify_packed_submission, write_submission

        test_cache, test_manifest = open_cache(args.data, args.output, "test")
        run, scores_path = infer(train_cache, train_manifest, test_cache, test_manifest, experiments, selected)
        report_path = run / "submission_check.json"
        if report_path.exists() and (run / "submission.csv").exists() and (run / "submission-top10.txt").exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            verified = verify_packed_submission(run / "submission.csv", run / "submission-top10.txt")
            if any(report[key] != value for key, value in verified.items()):
                raise ValueError("Submission files differ from recorded verification")
        else:
            report = write_submission(args.data, np.load(scores_path), run)
            save_json(report_path, report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
