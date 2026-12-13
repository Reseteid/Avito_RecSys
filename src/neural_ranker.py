from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metric import DISCOUNT_PREFIX


_SEED = 3021
_THREADS = 3
_ROW_BUDGET = 8192
_GROUP_BUDGET = 192
_VERSION = 1


class _Network(nn.Module):
    def __init__(self, feature_count: int):
        super().__init__()
        inputs = 2 * feature_count
        self.encoder = nn.Sequential(nn.Linear(inputs, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU())
        self.scorer = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.Linear(48, 1))
        self.skip = nn.Linear(inputs, 1, bias=False)

    def forward(self, x, lengths, group_ids):
        encoded = self.encoder(x)
        mean = torch.segment_reduce(encoded, "mean", lengths=lengths)
        maximum = torch.segment_reduce(encoded, "max", lengths=lengths)
        context = torch.cat((mean, maximum), dim=1)[group_ids]
        return (self.scorer(torch.cat((encoded, context), dim=1)) + self.skip(x)).flatten()


def _check_input(matrix: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.float32 or matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError("Expected a two-dimensional float32 matrix with at least one feature")
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or sizes.dtype.kind not in "ui" or (sizes <= 0).any() or sizes.sum() != len(matrix):
        raise ValueError("Expected positive integer group sizes covering all matrix rows")
    return sizes.astype(np.int64, copy=False)


def _normalizer(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(_SEED)
    rows = rng.choice(len(matrix), size=min(len(matrix), 24_000), replace=False)
    sample = matrix[rows]
    center = np.zeros(matrix.shape[1], dtype=np.float32)
    scale = np.ones_like(center)
    for i, column in enumerate(sample.T):
        valid = column[np.isfinite(column)]
        if valid.size:
            low, q1, median, q3, high = np.quantile(valid, (0.005, 0.25, 0.5, 0.75, 0.995))
            center[i] = median
            width = (float(q3) - float(q1)) / 1.349
            if width <= 1e-8:
                width = max(float(high) - float(median), float(median) - float(low)) / 2.576
            if width > 1e-8:
                scale[i] = width
    return center, scale


def _features(batch: np.ndarray, center: np.ndarray, scale: np.ndarray) -> torch.Tensor:
    missing = ~np.isfinite(batch)
    with np.errstate(over="ignore", invalid="ignore"):
        batch -= center
        batch /= scale
    batch[missing] = 0
    np.clip(batch, -1_000_000, 1_000_000, out=batch)
    np.arcsinh(batch, out=batch)
    return torch.from_numpy(np.concatenate((batch, missing), axis=1))


def _batches(order: np.ndarray, sizes: np.ndarray):
    cumulative = np.r_[0, sizes[order].cumsum()]
    first = 0
    while first < len(order):
        stop_at = cumulative[first] + _ROW_BUDGET
        limit = int(np.searchsorted(cumulative, stop_at, side="right")) - 1
        end = min(len(order), first + _GROUP_BUDGET, max(first + 1, limit))
        yield order[first:end]
        first = end


def _group_ids(lengths: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.repeat(np.arange(len(lengths), dtype=np.int64), lengths))


def _idcg(target: np.ndarray, starts: np.ndarray) -> np.ndarray:
    engaged = np.minimum(np.add.reduceat(target > 0, starts), 10)
    contacts = np.minimum(np.add.reduceat(target == 3, starts), 10)
    return (DISCOUNT_PREFIX[engaged] + 2.0 * DISCOUNT_PREFIX[contacts]).astype(np.float32)


def _loss(scores, gain, lengths, group_ids):
    # IDCG-normalized linear gains are weights, so normalizing them again would remove IDCG.
    peak = torch.segment_reduce(scores.detach(), "max", lengths=lengths)
    relative = scores - peak[group_ids]
    log_sum = torch.segment_reduce(relative.exp(), "sum", lengths=lengths).log()
    return ((log_sum[group_ids] - relative) * gain).sum() / len(lengths)


def _path(directory: Path, epoch: int) -> Path:
    return directory / f"epoch-{epoch:03d}.pt"


def _latest_epoch(directory: Path) -> int:
    return max((int(path.stem.split("-")[-1]) for path in directory.glob("epoch-*.pt")), default=0)


def _read(directory: Path, epoch: int) -> dict:
    state = torch.load(_path(directory, epoch), map_location="cpu", weights_only=True)
    if state["version"] != _VERSION or state["epoch"] != epoch:
        raise ValueError("Incompatible neural ranker checkpoint")
    return state


def _identity(matrix: np.ndarray, target: np.ndarray, sizes: np.ndarray) -> str:
    digest = hashlib.sha256(f"{matrix.shape}|{target.dtype}".encode())
    digest.update(sizes.tobytes())
    digest.update(target.tobytes())
    rows = np.linspace(0, len(matrix) - 1, min(len(matrix), 1024), dtype=np.int64)
    digest.update(matrix[rows].tobytes())
    return digest.hexdigest()


class NeuralRanker:
    def __init__(self, directory: Path, state: dict):
        self.directory = directory
        self.center = state["center"].numpy()
        self.scale = state["scale"].numpy()
        self.models: dict[int, _Network] = {}

    @torch.inference_mode()
    def predict(self, matrix: np.ndarray, sizes: np.ndarray, epoch: int) -> np.ndarray:
        sizes = _check_input(matrix, sizes)
        if matrix.shape[1] != len(self.center):
            raise ValueError("Prediction features do not match the trained feature count")
        network = self.models.get(epoch)
        if network is None:
            state = _read(self.directory, epoch)
            # A common normalizer is shared across epochs of the same training run.
            with torch.random.fork_rng(devices=[]):
                network = _Network(matrix.shape[1])
            network.load_state_dict(state["network"])
            self.models[epoch] = network.eval()
        offsets = np.r_[0, sizes.cumsum()]
        scores = np.empty(len(matrix), dtype=np.float32)
        for groups in _batches(np.arange(len(sizes)), sizes):
            start, end = offsets[groups[0]], offsets[groups[-1] + 1]
            lengths = sizes[groups]
            batch = _features(matrix[start:end].copy(), self.center, self.scale)
            scores[start:end] = network(batch, torch.from_numpy(lengths), _group_ids(lengths)).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Neural ranker produced invalid scores")
        return scores


def load_neural(directory: Path) -> NeuralRanker:
    directory = Path(directory)
    latest = _latest_epoch(directory)
    if not latest:
        raise FileNotFoundError(f"No neural ranker checkpoints in {directory}")
    torch.set_num_threads(_THREADS)
    return NeuralRanker(directory, _read(directory, latest))


def fit_neural(
    matrix: np.ndarray, target: np.ndarray, sizes: np.ndarray, epochs: int, directory: Path,
) -> NeuralRanker:
    sizes = _check_input(matrix, sizes)
    target = np.asarray(target)
    if target.shape != (len(matrix),) or not np.isin(target, (0, 1, 3)).all():
        raise ValueError("Expected one raw gain in {0, 1, 3} for every training row")
    if not len(matrix) or epochs < 1:
        raise ValueError("Neural ranker training needs data and at least one epoch")
    torch.set_num_threads(_THREADS)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    starts = sizes.cumsum() - sizes
    group_idcg = _idcg(target, starts)
    active = np.flatnonzero((group_idcg > 0) & (sizes > 1))
    if not len(active):
        raise ValueError("No training searches with positive gain and at least two candidates")
    identity = _identity(matrix, target, sizes)
    latest = _latest_epoch(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_SEED)
        network = _Network(matrix.shape[1])
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.0016, weight_decay=0.002)
    if latest:
        state = _read(directory, latest)
        if state["identity"] != identity:
            raise ValueError("Training data differs from this neural ranker checkpoint")
        center, scale = state["center"].numpy(), state["scale"].numpy()
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
    else:
        center, scale = _normalizer(matrix)
    for epoch in range(latest + 1, epochs + 1):
        order = np.random.default_rng(_SEED + epoch).permutation(active)
        total_loss = 0.0
        for groups in _batches(order, sizes):
            lengths = sizes[groups]
            shifts = starts[groups] - (lengths.cumsum() - lengths)
            rows = np.repeat(shifts, lengths) + np.arange(lengths.sum())
            batch = _features(matrix[rows], center, scale)
            gains = target[rows].astype(np.float32) / np.repeat(group_idcg[groups], lengths)
            lengths_tensor = torch.from_numpy(lengths)
            group_ids = _group_ids(lengths)
            optimizer.zero_grad(set_to_none=True)
            scores = network(batch, lengths_tensor, group_ids)
            loss = _loss(scores, torch.from_numpy(gains), lengths_tensor, group_ids)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(groups)
        state = {
            "version": _VERSION, "identity": identity, "epoch": epoch,
            "center": torch.from_numpy(center), "scale": torch.from_numpy(scale),
            "network": network.state_dict(), "optimizer": optimizer.state_dict(),
        }
        checkpoint = _path(directory, epoch)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, checkpoint)
        print(f"Neural ranker epoch {epoch}: loss {total_loss / len(active):.6f}", flush=True)
    return NeuralRanker(directory, state)
