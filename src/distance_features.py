from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from text_features import _WORDS


FEATURE_NAMES = (
    "dist_fragment_edit",
    "dist_word_bigram_jaccard",
    "dist_maxsim_query",
    "dist_maxsim_title",
    "dist_mutual_token_coverage",
    "dist_centroid_manhattan",
    "dist_ordered_maxsim_penalty",
)
_QUERY_TOKENS = 12
_TITLE_TOKENS = 20
_QUERY_CHARS = 64
_TITLE_CHARS = 144
_BATCH = 512


def _edit_pattern(query: str) -> dict[str, int]:
    matches = {}
    for i, character in enumerate(query):
        matches[character] = matches.get(character, 0) | (1 << i)
    return matches


def _fragment_edit(query: str, matches: dict[str, int], title: str) -> int:
    """Levenshtein distance to the best title substring via a bit-vector DP."""
    if query in title:
        return 0
    score = best = len(query)
    last_bit = 1 << (score - 1)
    mask = (last_bit << 1) - 1
    positive, negative = mask, 0
    for character in title:
        equal = matches.get(character, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        higher = negative | ~(horizontal | positive)
        lower = positive & horizontal
        score += bool(higher & last_bit) - bool(lower & last_bit)
        if score < best:
            best = score
        # A zero on the low bit allows a free prefix before the matching fragment.
        higher <<= 1
        lower <<= 1
        positive = (lower | ~(vertical | higher)) & mask
        negative = higher & vertical & mask
    return best


def _lexical_distances(text: list[str], queries: np.ndarray, titles: np.ndarray, result: np.ndarray) -> None:
    words = [_WORDS.findall(value.casefold().replace("ё", "е")) for value in text]
    normalized = [" ".join(tokens) for tokens in words]
    bigrams = [frozenset(zip(tokens, tokens[1:])) for tokens in words]
    patterns = {
        i: (normalized[i][:_QUERY_CHARS], _edit_pattern(normalized[i][:_QUERY_CHARS]))
        for i in np.unique(queries[queries >= 0]) if normalized[i]
    }
    for row in np.flatnonzero((queries >= 0) & (titles >= 0)):
        q_index, t_index = queries[row], titles[row]
        if q_index not in patterns or not normalized[t_index]:
            continue
        query, pattern = patterns[q_index]
        title = normalized[t_index][:_TITLE_CHARS]
        result[row, 0] = _fragment_edit(query, pattern, title) / len(query)
        if bigrams[q_index]:
            q_pairs, t_pairs = bigrams[q_index], bigrams[t_index]
            shared = len(q_pairs & t_pairs)
            result[row, 1] = 1.0 - shared / (len(q_pairs) + len(t_pairs) - shared)


def _token_distances(query: np.ndarray, title: np.ndarray) -> tuple[np.ndarray, ...]:
    similarities = query @ title.swapaxes(1, 2)
    np.clip(similarities, -1.0, 1.0, out=similarities)
    q_match = similarities.max(axis=2).mean(axis=1)
    t_match = similarities.max(axis=1).mean(axis=1)
    q_length = query.shape[1]
    best_title = similarities.argmax(axis=2)
    best_query = similarities.argmax(axis=1)
    mutually_matched = np.take_along_axis(best_query, best_title, axis=1) == np.arange(q_length)
    mutual = mutually_matched.mean(axis=1, dtype=np.float32)
    center_distance = np.abs(query.mean(axis=1) - title.mean(axis=1)).sum(axis=1)

    # Soft alignment permits reusing a title token, but the next match cannot move left.
    aligned = similarities[:, 0, :]
    for i in range(1, q_length):
        aligned = similarities[:, i, :] + np.maximum.accumulate(aligned, axis=1)
    order_penalty = np.maximum(0.0, q_match - aligned.max(axis=1) / q_length)
    return q_match, t_match, mutual, center_distance, order_penalty


def _mapped_embeddings(path: Path) -> np.memmap:
    from safetensors import safe_open

    # Validate the checkpoint before mapping its data buffer directly. The NumPy
    # safe_open backend materializes the full table when get_tensor is called.
    with safe_open(str(path), framework="np") as checkpoint:
        tensor = checkpoint.get_slice("embeddings")
        shape = tuple(tensor.get_shape())
        if tensor.get_dtype() != "F32" or len(shape) != 2 or not shape[1]:
            raise ValueError("Expected a two-dimensional float32 Potion embedding table")
    with path.open("rb") as file:
        header_bytes = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(header_bytes))
    start = header["embeddings"]["data_offsets"][0]
    return np.memmap(path, dtype="<f4", mode="r", offset=8 + header_bytes + start, shape=shape)


class DistanceEncoder:

    def __init__(self, encoder_dir: Path):
        from tokenizers import Tokenizer

        encoder_dir = Path(encoder_dir)
        self.tokenizer = Tokenizer.from_file(str(encoder_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_TITLE_TOKENS)
        self.special = {
            token_id for token in ("[UNK]", "<unk>", "[PAD]", "<pad>")
            if (token_id := self.tokenizer.token_to_id(token)) is not None
        }
        self.table = _mapped_embeddings(encoder_dir / "model.safetensors")
        if len(self.table) != self.tokenizer.get_vocab_size():
            raise ValueError("Expected a float32 Potion embedding for every tokenizer ID")

    def _token_ids(self, text: list[str]) -> tuple[np.ndarray, np.ndarray]:
        ids = np.zeros((len(text), _TITLE_TOKENS), dtype=np.int32)
        lengths = np.zeros(len(text), dtype=np.int32)
        for start in range(0, len(text), 1024):
            inputs = [value[:256] for value in text[start : start + 1024]]
            encodings = self.tokenizer.encode_batch_fast(inputs, add_special_tokens=False)
            for i, encoding in enumerate(encodings, start):
                tokens = [token for token in encoding.ids if token not in self.special]
                ids[i, : len(tokens)] = tokens
                lengths[i] = len(tokens)
        return ids, lengths

    def _semantic(self, text: list[str], queries: np.ndarray, titles: np.ndarray, result: np.ndarray) -> None:
        ids, lengths = self._token_ids(text)
        # Gather each used vector once in token ID order from the memory-mapped
        # checkpoint. The small in-memory table keeps pairwise lookup local.
        token_ids = np.unique(ids)
        table = self.table[token_ids]
        norms = np.sqrt(np.einsum("ij,ij->i", table, table))
        valid = np.isfinite(norms) & (norms > 0)
        np.divide(table, norms[:, None], out=table, where=valid[:, None])
        lookup = np.empty(len(self.table), dtype=np.int32)
        lookup[token_ids] = np.arange(len(token_ids), dtype=np.int32)
        ids = lookup[ids]
        positions = np.arange(_TITLE_TOKENS) < lengths[:, None]
        valid_positions = valid[ids]
        for i in np.flatnonzero((positions & ~valid_positions).any(axis=1)):
            kept = ids[i, positions[i] & valid_positions[i]]
            ids[i, : len(kept)] = kept
            lengths[i] = len(kept)

        rows = np.flatnonzero((queries >= 0) & (titles >= 0))
        q_length = np.minimum(lengths[queries[rows]], _QUERY_TOKENS)
        t_length = lengths[titles[rows]]
        has_tokens = (q_length > 0) & (t_length > 0)
        rows = rows[has_tokens]
        if not len(rows):
            return
        # Equal-length pairs need no masking or wasted dot products on padding vectors.
        dimensions = q_length[has_tokens] * (_TITLE_TOKENS + 1) + t_length[has_tokens]
        order = np.argsort(dimensions, kind="stable")
        rows, dimensions = rows[order], dimensions[order]
        boundaries = np.r_[0, np.flatnonzero(dimensions[1:] != dimensions[:-1]) + 1, len(rows)]
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            q_width, t_width = divmod(int(dimensions[start]), _TITLE_TOKENS + 1)
            for pos in range(start, stop, _BATCH):
                batch = rows[pos : min(pos + _BATCH, stop)]
                q_ids, t_ids = ids[queries[batch], :q_width], ids[titles[batch], :t_width]
                result[batch, 2:] = np.column_stack(_token_distances(table[q_ids], table[t_ids]))

    def features(self, query: pd.Series, title: pd.Series, sizes: np.ndarray) -> dict[str, np.ndarray]:
        sizes = np.asarray(sizes)
        if (sizes.ndim != 1 or sizes.dtype.kind not in "ui" or (sizes <= 0).any()
                or sizes.sum() != len(query) or len(query) != len(title)):
            raise ValueError("Text rows and positive integer search sizes must agree")
        result = np.full((len(query), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
        joined = pd.concat([query, title], ignore_index=True).astype("string")
        joined = joined.str.normalize("NFKC").str.replace(r"\[скрыто\]", " ", case=False, regex=True).str.strip()
        codes, unique = pd.factorize(joined.mask(joined.eq("")))
        if len(unique):
            queries, titles = np.split(codes, 2)
            text = unique.tolist()
            _lexical_distances(text, queries, titles, result)
            self._semantic(text, queries, titles, result)
        return {name: result[:, i] for i, name in enumerate(FEATURE_NAMES)}
