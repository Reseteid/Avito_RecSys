import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import rerank
from features import ARTIFACTS, DATA, open_cache, save_json, search_chunks, validate_groups


WORK = ARTIFACTS / "semantic"
ENCODER = ARTIFACTS / "embedding-encoder"
NAMES = ("semantic_cosine", "semantic_rank", "semantic_from_mean", "semantic_from_best")
BATCH_SIZE = 1_024
MAX_TOKENS = 64


def encoder_identity():
    from importlib.metadata import version

    identity = json.loads((ENCODER / "revision.json").read_text(encoding="utf-8-sig"))
    identity["model2vec"] = version("model2vec")
    identity["tokenizers"] = version("tokenizers")
    identity["pandas"] = pd.__version__
    identity["numpy"] = np.__version__
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        with (ENCODER / name).open("rb") as file:
            identity[name + "_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    return identity


def cache_destination(source, identity):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(identity, sort_keys=True).encode())
    return WORK / "cache" / (source.name + "-" + digest.hexdigest()[:12])


def cosine_features(query, title, sizes, encode):
    if len(query) != len(title) or sizes.sum() != len(query):
        raise ValueError("Text rows and search sizes must agree")
    text = pd.concat([query, title], ignore_index=True).astype("string")
    text = text.str.normalize("NFKC").str.replace(r"\[скрыто\]", " ", case=False, regex=True).str.strip()
    codes, unique = pd.factorize(text.mask(text.eq("")))
    queries, titles = np.split(codes, 2)
    cosine = np.full(len(query), np.nan, dtype=np.float32)
    if len(unique):
        vectors = np.asarray(encode(unique.tolist()), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(unique) or not np.isfinite(vectors).all():
            raise ValueError("Invalid sentence embeddings")
        norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors))
        observed = (queries >= 0) & (titles >= 0)
        rows = np.flatnonzero(observed & (norms[queries] > 0) & (norms[titles] > 0))
        for batch in np.array_split(rows, max(1, (len(rows) + 4095) // 4096)):
            q, t = queries[batch], titles[batch]
            dot = np.einsum("ij,ij->i", vectors[q], vectors[t])
            cosine[batch] = np.clip(dot / (norms[q] * norms[t]), -1, 1)
    slates = np.repeat(np.arange(len(sizes)), sizes)
    grouped = pd.Series(cosine).groupby(slates, sort=False)
    relative = (
        grouped.rank(method="average", pct=True),
        cosine - grouped.transform("mean"),
        cosine - grouped.transform("max"),
    )
    return np.column_stack((cosine, *relative)).astype(np.float32, copy=False)


def load_encoder():
    from model2vec import StaticModel

    model = StaticModel.from_pretrained(ENCODER)

    def encode(texts):
        return model.encode(
            texts, batch_size=BATCH_SIZE, show_progress_bar=False,
            use_multiprocessing=False, max_length=MAX_TOKENS,
        )

    return encode


def semantic_cache(split, identity, prepare=False):
    source, manifest = rerank.augmented_cache(split, *open_cache(DATA, ARTIFACTS, split))
    destination = cache_destination(source, identity)
    index = destination / "manifest.json"
    if index.exists():
        return destination, json.loads(index.read_text(encoding="utf-8"))
    if not prepare:
        raise ValueError(f"Prepare the {split} embedding features first")

    destination.mkdir(parents=True, exist_ok=True)
    encoder = None
    raw = search_chunks(DATA / f"{split}.csv.gz", split == "train")
    previous_search = None
    for number, (frame, shard) in enumerate(zip(raw, manifest["shards"], strict=True)):
        _, sizes = validate_groups(frame, previous_search)
        previous_search = frame["search_id"].iat[-1]
        if len(frame) != shard["rows"] or previous_search != shard["end"]:
            raise ValueError("Text and numeric feature shards do not align")
        output = destination / shard["part"]
        if output.is_file():
            continue
        if encoder is None:
            encoder = load_encoder()
        similarity = cosine_features(frame["query"], frame["title"], sizes, encoder)
        with np.load(source / shard["part"]) as data:
            values = dict(data)
        if not np.array_equal(sizes, values["sizes"]):
            raise ValueError("Cached search sizes differ from the raw data")
        values["x"] = np.column_stack((values["x"], similarity))
        temporary = output.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez(file, **values)
        os.replace(temporary, output)
        if number % 10 == 0:
            print(f"{split}: {number + 1} semantic shards ready", flush=True)

    result = {**manifest, "names": [*manifest["names"], *NAMES], "encoder": identity}
    save_json(index, result)
    return destination, result
