import argparse
import hashlib
import json
import shutil
import sys
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"
FILES = ("train.csv.gz", "test.csv.gz", "sample_submission.csv", "pack_submission.py")


def load_recipe():
    return json.loads((SOURCE / "release_recipe.json").read_text(encoding="utf-8"))


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(data, feature_module, recipe, local_encoder):
    from math import isclose

    import pandas as pd

    missing = [str(data / name) for name in FILES if not (data / name).is_file()]
    if missing:
        raise FileNotFoundError("Put the organizer files in the input directory: " + ", ".join(missing))
    packages = {}
    for requirement in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not requirement or requirement.startswith("#"):
            continue
        name, pin = requirement.split("==", 1)
        try:
            installed = version(name)
        except PackageNotFoundError as error:
            raise RuntimeError(f"Missing {name}. Run pip install -r requirements.txt") from error
        if not installed or installed.split("+", 1)[0] != pin:
            raise RuntimeError(f"Expected {name}=={pin}, found {installed}. Run pip install -r requirements.txt")
        packages[name] = installed
    models = recipe["models"]
    if not isclose(sum(model["weight"] for model in models.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Fixed release weights must sum to one")
    for split in ("train", "test"):
        path = data / f"{split}.csv.gz"
        with closing(feature_module.search_chunks(path, training=split == "train")) as chunks:
            frame = next(chunks, None)
        if frame is None:
            raise ValueError(f"Empty candidate file {path}")
        feature_module.validate_groups(frame, None)
    sample = pd.read_csv(data / "sample_submission.csv", nrows=0)
    if sample.columns.tolist() != ["search_id", "item_id", "score"]:
        raise ValueError("The organizer's sample_submission.csv header has changed")
    if local_encoder is not None:
        for name, digest in recipe["encoder"]["sha256"].items():
            if _sha256(local_encoder / name) != digest:
                raise ValueError(f"Local Potion snapshot does not match the release artifact {name}")
    return {"data_dir": str(data), "packages": packages, "release": recipe["release_id"],
            "checkpoints": {name: model["iterations"] for name, model in models.items()}}


def prepare_encoder(destination, specification, save_json, local=None):
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in specification["sha256"].items():
        target = destination / name
        if target.is_file() and _sha256(target) == expected:
            continue
        if local is None:
            from huggingface_hub import hf_hub_download

            upstream = Path(hf_hub_download(repo_id=specification["repo"], filename=name,
                                            revision=specification["revision"]))
        else:
            upstream = local / name
        if _sha256(upstream) != expected:
            raise ValueError(f"Potion file {name} does not match the pinned release checksum")
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copyfile(upstream, temporary)
        temporary.replace(target)
    metadata = {name: specification[name] for name in ("repo", "revision")}
    save_json(destination / "revision.json", metadata)


def blend_scores(predictions, sizes, recipe):
    import numpy as np

    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or sizes.dtype.kind not in "ui" or not len(sizes) or (sizes < 1).any():
        raise ValueError("Expected complete test search sizes")
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    settings = recipe["normalization"]
    components = []
    for name, model in recipe["models"].items():
        scores = predictions[name]
        if scores.shape != (sizes.sum(),) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid or misaligned test scores for {name}")
        means = np.add.reduceat(scores, starts) / sizes
        centered = scores - np.repeat(means, sizes)
        deviations = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
        scale = np.repeat(np.maximum(deviations, settings["floor"]), sizes)
        components.append(model["weight"] * np.clip(centered / scale, *settings["clip"]))
    return sum(components)


def make_submission(data, work, output, feature_module, recipe, local_encoder):
    feature_module.DATA = data
    feature_module.ARTIFACTS = work
    import advanced_features
    import advanced_models
    import embedding_features
    import rerank
    from submission import write_submission

    prepare_encoder(embedding_features.ENCODER, recipe["encoder"], feature_module.save_json, local_encoder)
    inputs = {}
    base = {}
    for split in ("train", "test"):
        feature_module.prepare(data, work, split)
        base[split] = feature_module.open_cache(data, work, split)
        rerank.augmented_cache(split, *base[split], prepare=True)
        inputs[split] = {kind: advanced_features.cache(kind, split, prepare=True)
                         for kind in ("context", "distance")}
    scores = {}
    for name, model in recipe["models"].items():
        kind = model["features"]
        if json.loads(json.dumps(advanced_models.TRIALS[name])) != model["config"]:
            raise ValueError(f"Shipped trainer differs from the frozen recipe for {name}")
        predictions, _ = advanced_models.get_predictions(name, inputs["train"][kind], inputs["test"][kind],
                                                         None, recipe["fit_last_day"], (model["iterations"],))
        scores[name] = predictions[0]
    sizes = rerank.fold_data(*base["test"], None)["sizes"]
    return write_submission(data, blend_scores(scores, sizes, recipe), output)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rebuild the four-component Avito v4 release from the organizer's inputs.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Organizer files (default: ./data)")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "work", help="Generated feature and model caches")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output", help="Generated submission files")
    parser.add_argument("--encoder-dir", type=Path, help="Use an existing local copy of the exact Potion snapshot")
    parser.add_argument("--verify", action="store_true", help="Check package versions, recipe and input headers only")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(SOURCE))
    import features

    data, work, output = (path.resolve() for path in (args.data_dir, args.work_dir, args.output_dir))
    local = args.encoder_dir.resolve() if args.encoder_dir is not None else None
    recipe = load_recipe()
    checked = verify_inputs(data, features, recipe, local)
    result = checked if args.verify else make_submission(data, work, output, features, recipe, local)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
