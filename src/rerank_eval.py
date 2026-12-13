import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

import rerank as experiment
from features import ARTIFACTS, DATA, ROOT, open_cache, save_json
from metric import ndcg_per_search
from submission import verify_packed_submission, write_submission


DEV = (2, 3)
CONTROL = 4
PRIOR = "first_round"
NEURAL = "neural_ir"
EPOCHS = (2, 4, 8)


def workspace(base):
    import catboost
    import lightgbm

    signature = hashlib.sha256(f"{base.name}|{catboost.__version__}|{lightgbm.__version__}".encode())
    for filename in ["rerank.py", "ir_features.py", "history_features.py", "run.py", "metric.py"]:
        signature.update((ROOT / filename).read_bytes())
    return experiment.WORK / signature.hexdigest()[:12]


def predict_neural(train, scoring, day, last_day, epochs, path):
    from neural_ranker import fit_neural, load_neural

    cache, manifest = train
    columns, _ = experiment.first.select_columns(
        manifest["names"], {"exclude": experiment.NO_RECENCY | {"category", "location_id"}}
    )
    ready = path / "ready.json"
    if ready.exists() and json.loads(ready.read_text(encoding="utf-8"))["epochs"] >= max(epochs):
        model = load_neural(path)
    else:
        matrix, labels, sizes = experiment.first.training_data(cache, manifest, columns, last_day, "lambdarank")
        target = np.where(labels == 2, 3, labels)
        print(f"Fitting {NEURAL} up to day {last_day}: {len(sizes):,} searches; {max(epochs)} epochs", flush=True)
        model = fit_neural(matrix, target, sizes, max(epochs), path)
        del matrix, target, labels, sizes
        save_json(ready, {"epochs": max(epochs), "last_day": last_day})
    cache, manifest = scoring
    predictions = [[] for _ in epochs]
    for shard in manifest["shards"]:
        with np.load(cache / shard["part"]) as data:
            sizes = data["sizes"]
            keep = np.ones(len(sizes), dtype=bool) if day is None else data["day"] == day
            if not keep.any():
                continue
            matrix = data["x"][np.ix_(np.repeat(keep, sizes), columns)]
            for parts, epoch in zip(predictions, epochs, strict=True):
                parts.append(model.predict(matrix, sizes[keep], epoch))
    return np.stack([np.concatenate(parts) for parts in predictions])


def neural_artifact_name():
    digest = hashlib.sha256((ROOT / "neural_ranker.py").read_bytes()).hexdigest()[:10]
    return f"{NEURAL}_{digest}"


def dev_iterations(name):
    return (120,) if name == PRIOR else EPOCHS if name == NEURAL else experiment.ROUNDS


def candidate_artifact_name(name, day, last_day, rounds):
    stem = neural_artifact_name() if name == NEURAL else name
    if day in DEV and last_day == day - 2 and rounds == dev_iterations(name):
        return stem
    return f"{stem}_d{day}_t{last_day}_r{'-'.join(map(str, rounds))}"


def fitted_tabular(cache, manifest, name, last_day, rounds, path):
    ready = path / "ready.json"
    if ready.is_file():
        _, feature_names = experiment.first.select_columns(
            manifest["names"], {"exclude": experiment.NO_RECENCY}
        )
        expected = {"last_day": last_day, "rounds": rounds, "name": name, "features": feature_names}
        if json.loads(ready.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"Model metadata does not match the requested fit: {path}")
    return experiment.fit(cache, manifest, name, last_day, rounds, path)


def predict_candidate(name, base, augmented, day, last_day, rounds, destination):
    stem = candidate_artifact_name(name, day, last_day, rounds)
    file = destination / (stem + "_predictions.npy")
    if file.exists():
        cached = np.load(file)
        if cached.ndim != 2 or len(cached) != len(rounds):
            raise ValueError(f"Prediction cache does not match the requested iterations: {file}")
        return cached
    if name == NEURAL:
        predictions = predict_neural(augmented, augmented, day, last_day, rounds, destination / stem)
    elif name == PRIOR:
        cache, manifest = base
        model = experiment.previous_model(cache, manifest, last_day, destination / stem)
        predictions = experiment.predict(cache, manifest, day, rounds, model)
    else:
        cache, manifest = augmented if experiment.CONFIGS[name][1] else base
        model = fitted_tabular(cache, manifest, name, last_day, max(rounds), destination / stem)
        predictions = experiment.predict(cache, manifest, day, rounds, model)
    experiment.save_npy(file, predictions)
    return predictions


def fold_scores(data, predictions):
    return ndcg_per_search(data["target"], predictions, data["sizes"])


def score_record(folds, prediction):
    daily = {}
    for day, data in folds.items():
        values = fold_scores(data, prediction(day))
        finite = values[np.isfinite(values)]
        daily[day] = {"ndcg": float(finite.mean()), "searches_with_action": len(finite)}
    total = sum(v["searches_with_action"] for v in daily.values())
    mean = sum(v["ndcg"] * v["searches_with_action"] for v in daily.values()) / total
    return {"ndcg": mean, "days": daily}


def measure_dev(base, augmented, output, base_only):
    folds = {day: experiment.fold_data(*base, day) for day in DEV}
    names = [name for name, (_, needs_ir) in experiment.CONFIGS.items() if not base_only or not needs_ir]
    if not base_only:
        names.append(NEURAL)
    cached = {}
    records = []
    previous_setting = (PRIOR, 120)
    ceilings = {}
    for day, data in folds.items():
        directory = output / f"day{day}"
        ceilings[day] = {
            k: experiment.shortlist_ceiling(data["target"], data["pctr"], data["sizes"], k)
            for k in (15, 20, 25)
        }
        cached[day] = {("pctr", 0): data["pctr"]}
        for name in [PRIOR, *names]:
            rounds = dev_iterations(name)
            predictions = predict_candidate(name, base, augmented, day, day - 2, rounds, directory)
            for i, n in enumerate(rounds):
                cached[day][name, n] = predictions[i]
            save_json(directory / (name + "_metrics.json"), {
                n: float(np.nanmean(fold_scores(data, predictions[i]))) for i, n in enumerate(rounds)
            })

    def candidate(settings, history_weight=0):
        return {"models": settings, "history_weight": history_weight, **score_record(
            folds,
            lambda day: experiment.combined_score(
                [cached[day][tuple(setting)] for setting in settings], folds[day]["sizes"],
                folds[day].get("history"), history_weight,
            ),
        )}

    records.extend(candidate([setting]) for setting in cached[DEV[0]])
    records.sort(key=lambda result: -result["ndcg"])
    if not base_only:
        unique_families = {}
        for record in records:
            name, _ = record["models"][0]
            family = experiment.CONFIGS[name][0] if name in experiment.CONFIGS else name
            unique_families.setdefault(family, record["models"][0])
        seeds = list(unique_families.values())[:4]
        for a, b in combinations(seeds, 2):
            records.append(candidate([a, b]))
        records.sort(key=lambda result: -result["ndcg"])
        leader = records[0]
        for day in DEV:
            folds[day]["history"] = experiment.history_scores("train", base[1], day - 2, day, output / f"day{day}")
        history_options = [candidate(leader["models"], weight) for weight in (0.25, 0.5)]
        for method in history_options:
            method["improves_both_days"] = all(
                method["days"][day]["ndcg"] > leader["days"][day]["ndcg"] for day in DEV
            )
        records.extend(history_options)
        records.sort(key=lambda result: -result["ndcg"])
    selected = next(record for record in records if record.get("improves_both_days", True))
    result = {"selected": selected, "shortlist": ceilings, "scores": records}
    save_json(output / ("base_comparison.json" if base_only else "selection.json"), result)
    one_per_model = {}
    for record in records:
        one_per_model.setdefault(tuple(name for name, _ in record["models"]), record)
    for record in one_per_model.values():
        print(json.dumps(record), flush=True)
    print("Selected " + json.dumps(selected), flush=True)
    return selected


def selected_scores(selected, base, augmented, day, last_day, directory, test=None):
    if test is None:
        eval_base, eval_augmented = base, augmented
    else:
        eval_base, eval_augmented = test
        if base[1]["names"] != eval_base[1]["names"] or augmented[1]["names"] != eval_augmented[1]["names"]:
            raise ValueError("Train and test feature schemas differ")
    data = experiment.fold_data(*eval_base, day)
    pieces = []
    for name, rounds in selected["models"]:
        if name == "pctr":
            scores = data["pctr"]
        elif test is None:
            scores = predict_candidate(name, base, augmented, day, last_day, (rounds,), directory)[0]
        elif name == NEURAL:
            scores = predict_neural(augmented, eval_augmented, None, last_day, (rounds,),
                                    directory / neural_artifact_name())[0]
        else:
            if name == PRIOR:
                model = experiment.previous_model(*base, last_day, directory / name)
                cache, manifest = eval_base
            else:
                use_ir = experiment.CONFIGS[name][1]
                model = fitted_tabular(*(augmented if use_ir else base), name, last_day, rounds, directory / name)
                cache, manifest = eval_augmented if use_ir else eval_base
            scores = experiment.predict(cache, manifest, None, (rounds,), model)[0]
        pieces.append(scores)
    weight = selected["history_weight"]
    history = None
    if weight:
        history = experiment.history_scores(
            "train" if test is None else "test", eval_base[1], last_day, day, directory
        )
    return data, experiment.combined_score(pieces, data["sizes"], history, weight)


def paired_interval(new, previous):
    differences = new - previous
    differences = differences[np.isfinite(differences)]
    rng = np.random.default_rng(128)
    means = [differences[rng.integers(len(differences), size=len(differences))].mean() for _ in range(2_000)]
    return np.quantile(means, [0.025, 0.975]).tolist()


def selection_fingerprint(selected, test_cache=None):
    settings = {key: selected[key] for key in ("models", "history_weight")}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(Path(__file__).read_bytes())
    if any(name == NEURAL for name, _ in selected["models"]):
        digest.update(neural_artifact_name().encode())
    if test_cache is not None:
        digest.update(test_cache.name.encode())
    return digest.hexdigest()[:10]


def control_report(selected, base, augmented, output):
    directory = output / f"control{CONTROL}-{selection_fingerprint(selected)}"
    report_file = directory / "comparison.json"
    if report_file.exists():
        return json.loads(report_file.read_text(encoding="utf-8"))
    data, new = selected_scores(selected, base, augmented, CONTROL, CONTROL - 2, directory)
    previous = predict_candidate(PRIOR, base, augmented, CONTROL, CONTROL - 2, (120,), directory)[0]
    methods = {"pctr": data["pctr"], "first_round": previous, "second_round": new}
    values = {name: fold_scores(data, score) for name, score in methods.items()}
    overall = {name: float(np.nanmean(metric)) for name, metric in values.items()}
    contact = np.where(data["target"] == 3, 3, 0)
    report = {
        "selection": selected,
        "ndcg": overall,
        "delta_against_first": overall["second_round"] - overall["first_round"],
        "paired_95_ci": paired_interval(values["second_round"], values["first_round"]),
        "searches_with_action": int(np.isfinite(values["pctr"]).sum()),
        "contact_ndcg": {name: float(np.nanmean(ndcg_per_search(contact, score, data["sizes"])))
                         for name, score in methods.items()},
        "promote": overall["second_round"] > overall["first_round"],
    }
    save_json(report_file, report)
    return report


def finalize(selected, base, augmented, output):
    base_test = open_cache(DATA, ARTIFACTS, "test")
    directory = output / ("submission-" + selection_fingerprint(selected, base_test[0]))
    report_file = directory / "verification.json"
    if report_file.exists() and all((directory / f).exists() for f in ("submission.csv", "submission-top10.txt")):
        report = json.loads(report_file.read_text(encoding="utf-8"))
        verified = verify_packed_submission(directory / "submission.csv", directory / "submission-top10.txt")
        if any(report[key] != value for key, value in verified.items()):
            raise ValueError("Submission differs from the verification report")
        return report
    augmented_test = experiment.augmented_cache("test", *base_test)
    cache, manifest = base
    train_days = [load_days(cache / shard["part"]).max() for shard in manifest["shards"]]
    test_cache, test_manifest = base_test
    test_days = [load_days(test_cache / shard["part"]).min() for shard in test_manifest["shards"]]
    last_day = min(int(max(train_days)), int(min(test_days)) - 2)
    file = directory / "scores.npy"
    if file.exists():
        scores = np.load(file)
    else:
        _, scores = selected_scores(selected, base, augmented, None, last_day, directory,
                                    test=(base_test, augmented_test))
        experiment.save_npy(file, scores)
    report = write_submission(DATA, scores, directory)
    save_json(report_file, report)
    return report


def load_days(path):
    with np.load(path) as arrays:
        return arrays["day"]


def evaluate_run(stage):
    base = open_cache(DATA, ARTIFACTS, "train")
    output = workspace(base[0])
    if stage == "base":
        measure_dev(base, None, output, base_only=True)
        return
    augmented = experiment.augmented_cache("train", *base)
    if stage in ("dev", "all"):
        selected = measure_dev(base, augmented, output, base_only=False)
    else:
        selected = json.loads((output / "selection.json").read_text(encoding="utf-8"))["selected"]
    if stage in ("holdout", "all", "final"):
        report = control_report(selected, base, augmented, output)
        print(json.dumps(report), flush=True)
        if stage in ("final", "all") and report["promote"]:
            print(json.dumps(finalize(selected, base, augmented, output), ensure_ascii=False), flush=True)
