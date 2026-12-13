from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from metric import DISCOUNT_PREFIX
from neural_ranker import _check_input, _features, _idcg, _normalizer


_VERSION = 1
_THREADS = 3
_MAX_GROUPS = 128
_PAIR_BUDGET = 240_000
_PAIR_WEIGHT = 0.25
_DISCOUNT_PREFIX = torch.tensor(DISCOUNT_PREFIX, dtype=torch.float32)


class _Network(nn.Module):
    def __init__(self, feature_count: int, width: int):
        super().__init__()
        inputs = 2 * feature_count
        self.encoder = nn.Sequential(nn.Linear(inputs, width), nn.SiLU())
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.output_norm = nn.LayerNorm(width)
        self.scorer = nn.Linear(width, 1)
        self.skip = nn.Linear(inputs, 1, bias=False)

    def forward(self, features, valid):
        features = features.masked_fill(~valid.unsqueeze(-1), 0.0)
        encoded = self.encoder(features)
        context, _ = self.attention(encoded, encoded, encoded, key_padding_mask=~valid, need_weights=False)
        encoded = self.attention_norm(encoded + context)
        encoded = self.output_norm(encoded + self.feedforward(encoded))
        scores = (self.scorer(encoded) + self.skip(features)).squeeze(-1)
        return scores.masked_fill(~valid, 0.0)


def _batches(order: np.ndarray, sizes: np.ndarray):
    first = 0
    while first < len(order):
        batch = order[first:first + _MAX_GROUPS]
        padded_widths = np.maximum.accumulate(sizes[batch])
        used = np.arange(1, len(batch) + 1) * padded_widths**2
        count = max(1, int(np.count_nonzero(used <= _PAIR_BUDGET)))
        yield batch[:count]
        first += count


def _batch(matrix, sizes, starts, groups, center, scale):
    lengths = sizes[groups]
    positions = np.arange(lengths.max())
    observed = positions[None, :] < lengths[:, None]
    rows = (starts[groups, None] + positions[None, :])[observed]
    valid = torch.from_numpy(observed)
    features = torch.zeros((*valid.shape, 2 * matrix.shape[1]), dtype=torch.float32)
    features[valid] = _features(matrix[rows], center, scale)
    return features, valid, rows


def _listwise_loss(scores, gains, valid, idcg):
    log_probabilities = F.log_softmax(scores.masked_fill(~valid, -torch.inf), dim=1)
    log_probabilities = log_probabilities.masked_fill(~valid, 0.0)
    weighted_gains = gains.masked_fill(~valid, 0.0)
    return (-(log_probabilities * weighted_gains).sum(dim=1) / idcg).mean()


@torch.no_grad()
def _discounts_by_candidate(scores, valid):
    ranked_scores, order = scores.masked_fill(~valid, -torch.inf).sort(dim=1, descending=True)
    positions = torch.arange(scores.size(1)).expand_as(order)
    different = ranked_scores[:, 1:] != ranked_scores[:, :-1]
    edge = torch.ones_like(valid[:, :1])
    starts = torch.cat((edge, different), dim=1)
    stops = torch.cat((different, edge), dim=1)
    first = torch.where(starts, positions, 0).cummax(dim=1).values
    last = torch.where(stops, positions + 1, scores.size(1)).flip((1,)).cummin(dim=1).values.flip((1,))
    # Tied predictions share the mean discount of their positions. Their order in
    # the input file therefore cannot affect training, including at the cutoff.
    discount_sum = _DISCOUNT_PREFIX[last.clamp(max=10)] - _DISCOUNT_PREFIX[first.clamp(max=10)]
    discounts = discount_sum / (last - first)
    return torch.zeros_like(scores).scatter_(1, order, discounts).masked_fill(~valid, 0.0)


def _pairwise_loss(scores, gains, valid, idcg):
    discounts = _discounts_by_candidate(scores.detach(), valid)
    gain_gap = (gains[:, :, None] - gains[:, None, :]).clamp_min(0.0)
    discount_gap = (discounts[:, :, None] - discounts[:, None, :]).abs()
    pairs = valid[:, :, None] & valid[:, None, :]
    weights = (gain_gap * discount_gap).masked_fill(~pairs, 0.0)
    scores = scores.masked_fill(~valid, 0.0)
    logistic = F.softplus(scores[:, None, :] - scores[:, :, None])
    return ((weights * logistic).sum(dim=(1, 2)) / idcg).mean()


def _path(directory: Path, epoch: int) -> Path:
    return directory / f"epoch-{epoch:03d}.pt"


def _latest_epoch(directory: Path) -> int:
    return max((int(path.stem.removeprefix("epoch-")) for path in directory.glob("epoch-*.pt")
                if path.stem.removeprefix("epoch-").isdecimal()), default=0)


def _read(directory: Path, epoch: int) -> dict:
    state = torch.load(_path(directory, epoch), map_location="cpu", weights_only=True)
    if state.get("format") != "slate-ranker" or state.get("version") != _VERSION or state.get("epoch") != epoch:
        raise ValueError("Incompatible slate ranker checkpoint")
    return state


def _identity(matrix, target, sizes) -> str:
    digest = hashlib.sha256(f"{matrix.shape}|{matrix.dtype}|{target.dtype}".encode())
    digest.update(sizes.tobytes())
    digest.update(target.tobytes())
    for start in range(0, len(matrix), 8192):
        rows = np.ascontiguousarray(matrix[start:start + 8192])
        digest.update(memoryview(rows).cast("B"))
    return digest.hexdigest()


class SlateRanker:
    def __init__(self, directory: Path, state: dict):
        self.directory = directory
        self.identity = state["identity"]
        self.settings = state["settings"]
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
            if state["identity"] != self.identity or state["settings"] != self.settings:
                raise ValueError("Checkpoint is from a different slate ranker run")
            with torch.random.fork_rng(devices=[]):
                network = _Network(matrix.shape[1], self.settings["width"])
            network.load_state_dict(state["network"])
            self.models[epoch] = network.eval()
        starts = sizes.cumsum() - sizes
        scores = np.empty(len(matrix), dtype=np.float32)
        for groups in _batches(np.arange(len(sizes)), sizes):
            features, valid, rows = _batch(matrix, sizes, starts, groups, self.center, self.scale)
            scores[rows] = network(features, valid)[valid].numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Slate ranker produced invalid scores")
        return scores


def load_slate_ranker(directory: Path) -> SlateRanker:
    directory = Path(directory)
    latest = _latest_epoch(directory)
    if not latest:
        raise FileNotFoundError(f"No slate ranker checkpoints in {directory}")
    torch.set_num_threads(_THREADS)
    return SlateRanker(directory, _read(directory, latest))


def fit_slate_ranker(
    matrix: np.ndarray, target: np.ndarray, sizes: np.ndarray, epochs: int, directory: Path,
    *, objective: str = "listwise", seed: int = 120, width: int = 48, lr: float = 0.001,
) -> SlateRanker:
    sizes = _check_input(matrix, sizes)
    target = np.asarray(target)
    if target.shape != (len(matrix),) or not np.isin(target, (0, 1, 3)).all():
        raise ValueError("Expected one raw gain in {0, 1, 3} for every training row")
    if not len(matrix) or epochs < 1:
        raise ValueError("Slate ranker training needs data and at least one epoch")
    if objective not in ("listwise", "hybrid"):
        raise ValueError("Expected objective 'listwise' or 'hybrid'")
    if width < 4 or width % 4 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive width divisible by 4 and a positive learning rate")

    torch.set_num_threads(_THREADS)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    starts = sizes.cumsum() - sizes
    group_idcg = _idcg(target, starts)
    active = np.flatnonzero(np.maximum.reduceat(target, starts) > np.minimum.reduceat(target, starts))
    if not len(active):
        raise ValueError("No training searches where the order affects NDCG")
    identity = _identity(matrix, target, sizes)
    settings = {"objective": objective, "seed": int(seed), "width": int(width), "lr": float(lr)}
    latest = _latest_epoch(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = _Network(matrix.shape[1], width)
    optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=0.002)
    if latest:
        state = _read(directory, latest)
        if state["identity"] != identity or state["settings"] != settings:
            raise ValueError("Training data or settings differ from this slate ranker checkpoint")
        center, scale = state["center"].numpy(), state["scale"].numpy()
        network.load_state_dict(state["network"])
        optimizer.load_state_dict(state["optimizer"])
    else:
        center, scale = _normalizer(matrix)

    for epoch in range(latest + 1, epochs + 1):
        order = np.random.default_rng(seed + epoch).permutation(active)
        total_loss = 0.0
        for groups in _batches(order, sizes):
            features, valid, rows = _batch(matrix, sizes, starts, groups, center, scale)
            gains = torch.zeros_like(valid, dtype=torch.float32)
            gains[valid] = torch.from_numpy(target[rows].astype(np.float32, copy=False))
            idcg = torch.from_numpy(group_idcg[groups])
            optimizer.zero_grad(set_to_none=True)
            scores = network(features, valid)
            loss = _listwise_loss(scores, gains, valid, idcg)
            if objective == "hybrid":
                loss = loss + _PAIR_WEIGHT * _pairwise_loss(scores, gains, valid, idcg)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(groups)

        state = {
            "format": "slate-ranker", "version": _VERSION, "identity": identity,
            "settings": settings, "epoch": epoch,
            "center": torch.from_numpy(center), "scale": torch.from_numpy(scale),
            "network": network.state_dict(), "optimizer": optimizer.state_dict(),
        }
        checkpoint = _path(directory, epoch)
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, checkpoint)
        print(f"Slate ranker {objective} epoch {epoch}: loss {total_loss / len(active):.6f}", flush=True)
    return SlateRanker(directory, state)
