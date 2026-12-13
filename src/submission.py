import base64
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zlib

import numpy as np
import pandas as pd


KEY = ["search_id", "item_id"]
COLUMNS = [*KEY, "score"]
ID_TYPES = dict.fromkeys(KEY, "string")


def _read_keys(path):
    keys = pd.read_csv(path, usecols=KEY, dtype=ID_TYPES, keep_default_na=False)
    keys = keys[KEY]
    if keys.empty or keys.eq("").any().any() or keys.duplicated().any():
        raise ValueError(f"Expected nonempty, unique candidate pairs in {path.name}")
    return keys


def _write_ordered_csv(data_dir, scores, path):
    test = _read_keys(data_dir / "test.csv.gz")
    template = _read_keys(data_dir / "sample_submission.csv")
    if scores.shape != (len(test),):
        raise ValueError(f"Expected {len(test)} scores in test row order, got {scores.shape}")
    if len(test) != len(template):
        raise ValueError("The template and test contain different candidate pairs")
    if not test.equals(template):
        test = test.sort_values(KEY)
        ordered_template = template.sort_values(KEY)
        if not test.reset_index(drop=True).equals(ordered_template.reset_index(drop=True)):
            raise ValueError("The template and test contain different candidate pairs")
        template_scores = np.empty_like(scores)
        template_scores[ordered_template.index.to_numpy()] = scores[test.index.to_numpy()]
        scores = template_scores
    template["score"] = scores
    template.to_csv(path, index=False)


def verify_packed_submission(csv_path: Path, packed_path: Path) -> dict:
    csv_path = Path(csv_path)
    packed_path = Path(packed_path)
    frame = pd.read_csv(csv_path, dtype=ID_TYPES, keep_default_na=False, float_precision="round_trip")
    if frame.columns.tolist() != COLUMNS or frame.empty:
        raise ValueError("Invalid submission CSV columns or empty submission")
    frame = frame.sort_values(KEY)
    scores = frame["score"].to_numpy(dtype=np.float64)
    if frame[KEY].eq("").any().any() or frame.duplicated(KEY).any() or not np.isfinite(scores).all():
        raise ValueError("Invalid submission candidate pairs or scores")

    digest = hashlib.sha256()
    for search, item in frame[KEY].itertuples(index=False, name=None):
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
    fingerprint = digest.hexdigest()

    search_ids = frame["search_id"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(search_ids[1:] != search_ids[:-1]) + 1, len(frame)]
    sizes = np.diff(boundaries)
    largest = sizes.max()
    dtype = "u1" if largest <= 256 else "<u2" if largest <= 65536 else "<u4"
    lines = packed_path.read_text(encoding="ascii").splitlines()
    if len(lines) != 3 or lines[:2] != ["BOOTCAMP-TOP10-1", fingerprint]:
        raise ValueError("Invalid packed submission header or candidate fingerprint")
    try:
        compressed = base64.b64decode(lines[2], validate=True)
        payload = zlib.decompressobj()
        raw = payload.decompress(compressed)
        if not payload.eof or payload.unused_data:
            raise ValueError("Invalid compressed payload length")
        indexes = np.frombuffer(raw, dtype=dtype)
    except (ValueError, zlib.error) as error:
        raise ValueError("Invalid packed submission payload") from error

    top10_count = np.minimum(sizes, 10).sum()
    if len(indexes) != top10_count:
        raise ValueError("Unexpected number of packed positions")
    offset = 0
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        # Stable score sort breaks ties by item_id since the slice is already in item order.
        expected = np.argsort(-scores[start:stop], kind="stable")[:10]
        end = offset + len(expected)
        if not np.array_equal(indexes[offset:end], expected):
            raise ValueError(f"Packed rank differs from CSV for search_id {search_ids[start]}")
        offset = end
    return {
        "rows": len(frame),
        "searches": len(sizes),
        "top10_positions": int(top10_count),
        "test_fingerprint": fingerprint,
        "packed_bytes": packed_path.stat().st_size,
    }


def write_submission(data_dir: Path, scores: np.ndarray, output_dir: Path) -> dict:
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected a one-dimensional array of finite scores")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "submission.csv"
    packed_path = output_dir / "submission-top10.txt"
    with TemporaryDirectory(prefix="submission-", dir=output_dir) as temporary_dir:
        staged_csv = Path(temporary_dir) / csv_path.name
        staged_pack = Path(temporary_dir) / packed_path.name
        _write_ordered_csv(data_dir, scores, staged_csv)
        packer = subprocess.run(
            [sys.executable, str(data_dir / "pack_submission.py"), str(staged_csv),
             "--candidates", str(data_dir / "test.csv.gz"), "--output", str(staged_pack)],
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, encoding="utf-8", check=False,
        )
        if packer.returncode:
            raise RuntimeError(f"Official packer failed: {packer.stderr.strip()}")
        result = verify_packed_submission(staged_csv, staged_pack)
        staged_csv.replace(csv_path)
        staged_pack.replace(packed_path)
    return {**result, "submission_csv": str(csv_path), "submission_top10": str(packed_path)}
