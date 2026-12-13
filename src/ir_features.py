from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain

import numpy as np
import pandas as pd

from text_features import _NUMBERS, _Text, _query_parts, _title_parts


FEATURE_NAMES = (
    "ir_bm25",
    "ir_idf_query_coverage",
    "ir_idf_stem_coverage",
    "ir_highest_matched_idf_fraction",
    "ir_rarest_term_position",
    "ir_trigram_query_coverage",
    "ir_trigram_cosine",
    "ir_model_coverage",
    "ir_model_family_conflict",
    "ir_number_order_coverage",
    "ir_token_order_coverage",
    "ir_min_match_span",
)

_LEADING_LETTERS = re.compile(r"[a-zа-я]+(?=[0-9])")
_CONFUSABLES = str.maketrans("авсенкморхут", "abcehkmopxyt")
_NAN = np.nan


@dataclass(slots=True)
class _Query:
    text: _Text
    trigrams: frozenset[str]
    models: dict[str, str]
    token_mask: dict[str, int]
    number_mask: dict[str, int]
    number_count: int


@dataclass(slots=True)
class _Title:
    text: _Text
    tokens: list[str]
    counts: Counter[str]
    trigrams: frozenset[str]
    models: frozenset[str]
    families: frozenset[str]
    numbers: list[str]


def _trigrams(plain: str) -> frozenset[str]:
    return frozenset(plain[i : i + 3] for i in range(len(plain) - 2))


def _models(tokens: list[str], allow_suffix: bool) -> frozenset[str]:
    models = set()
    previous = ""
    for token in tokens:
        if token.isdecimal():
            if previous.isalpha() and len(previous) <= 9:
                models.add(previous + token)
        elif _NUMBERS.search(token):
            models.add(token)
            if token[0].isdecimal() and previous.isalpha() and len(previous) <= 6:
                if allow_suffix:
                    models.add(previous + token)
            if allow_suffix:
                prefix = _LEADING_LETTERS.match(token)
                if prefix:
                    suffix = token[prefix.end() :]
                    if not suffix.isdecimal():
                        models.add(suffix)
        previous = token
    return frozenset(model.translate(_CONFUSABLES) for model in models)


def _position_masks(values: list[str]) -> dict[str, int]:
    masks = {}
    for position, value in enumerate(values):
        masks[value] = masks.get(value, 0) | (1 << position)
    return masks


@lru_cache(maxsize=4_096)
def _query(value: str) -> _Query:
    text = _query_parts(value)
    tokens = text.plain.split()
    models = _models(tokens, allow_suffix=False) if text.numbers else ()
    numbers = _NUMBERS.findall(text.plain) if text.numbers else []
    return _Query(
        text, _trigrams(text.plain), {model: _NUMBERS.sub("", model) for model in models},
        _position_masks(tokens), _position_masks(numbers), len(numbers),
    )


@lru_cache(maxsize=4_096)
def _title(value: str) -> _Title:
    text = _title_parts(value)
    tokens = text.plain.split()
    models = _models(tokens, allow_suffix=True) if text.numbers else frozenset()
    return _Title(
        text, tokens, Counter(tokens), _trigrams(text.plain), models,
        frozenset(_NUMBERS.sub("", model) for model in models),
        _NUMBERS.findall(text.plain) if text.numbers else [],
    )


def _ordered_matches(query_masks: dict[str, int], title_values: list[str]) -> int:
    # Each bit records where the longest common subsequence grows in the query.
    row = 0
    for word in title_values:
        matches = query_masks.get(word, 0)
        if matches:
            candidates = matches | row
            row = candidates & ~(candidates - ((row << 1) | 1))
    return row.bit_count()


def _match_span(matches: frozenset[str], tokens: list[str]) -> float:
    if len(matches) < 2:
        return _NAN
    last_positions = {}
    span = len(tokens)
    for pos, term in enumerate(tokens):
        if term in matches:
            last_positions[term] = pos
            if len(last_positions) == len(matches):
                span = min(span, pos - min(last_positions.values()) + 1)
    return span / len(matches)


@lru_cache(maxsize=256)
def _idf_by_frequency(n_docs: int) -> tuple[float, ...]:
    return tuple(math.log((n_docs + 1) / (frequency + 0.5)) for frequency in range(n_docs + 1))


def _query_weights(query: _Query, df: Counter[str], stems_df: Counter[str], idf: tuple[float, ...]):
    weights = {word: idf[df[word]] for word in query.text.words}
    stem_weights = {stem: idf[stems_df[stem]] for stem in query.text.stems}
    term_freqs = {word: df[word] for word in weights if df[word]}
    minimum_freq = min(term_freqs.values(), default=0)
    rare_terms = {word for word, frequency in term_freqs.items() if frequency == minimum_freq}
    return weights, stem_weights, math.fsum(weights.values()), math.fsum(stem_weights.values()), rare_terms


def ir_features(frame: pd.DataFrame, sizes: np.ndarray) -> dict[str, np.ndarray]:
    sizes = np.asarray(sizes)
    if sizes.ndim != 1 or sizes.dtype.kind not in "ui" or (sizes <= 0).any() or sizes.sum() != len(frame):
        raise ValueError("sizes must contain positive integer lengths covering the frame")
    queries = frame["query"].to_numpy()
    titles = frame["title"].to_numpy()
    result = np.full((len(frame), len(FEATURE_NAMES)), _NAN, dtype=np.float32)
    start = 0
    for size in sizes:
        end = start + int(size)
        documents = [_title(value if isinstance(value, str) else "") for value in titles[start:end]]
        doc_count = sum(doc.text.count > 0 for doc in documents)
        if not doc_count:
            start = end
            continue
        mean_length = sum(doc.text.count for doc in documents) / doc_count
        df = Counter(chain.from_iterable(doc.text.words for doc in documents))
        stem_df = Counter(chain.from_iterable(doc.text.stems for doc in documents))
        idf = _idf_by_frequency(doc_count)
        weights_by_query = {}
        for i, t in enumerate(documents, start):
            value = queries[i]
            if not t.text.count or not isinstance(value, str):
                continue
            q = _query(value)
            if not q.text.count:
                continue
            if value not in weights_by_query:
                weights_by_query[value] = _query_weights(q, df, stem_df, idf)
            weights, stem_weights, total, stem_total, rare_terms = weights_by_query[value]
            shared = q.text.words & t.text.words
            tf_norm = 1.2 * (0.25 + 0.75 * t.text.count / mean_length)
            bm25 = math.fsum(weights[w] * 2.2 * t.counts[w] / (t.counts[w] + tf_norm) for w in shared)
            shared_tri = len(q.trigrams & t.trigrams)
            rare_pos = next((pos for pos, token in enumerate(t.tokens) if token in rare_terms), _NAN)
            result[i] = (
                bm25,
                math.fsum(weights[w] for w in shared) / total,
                math.fsum(stem_weights[w] for w in q.text.stems & t.text.stems) / stem_total,
                max((weights[w] for w in shared), default=0.0) / max(weights.values()),
                rare_pos / max(1, t.text.count - 1),
                shared_tri / len(q.trigrams),
                shared_tri / math.sqrt(len(q.trigrams) * len(t.trigrams)),
                len(q.models.keys() & t.models) / len(q.models) if q.models else _NAN,
                any(family in t.families and model not in t.models for model, family in q.models.items())
                if q.models and t.models else _NAN,
                _ordered_matches(q.number_mask, t.numbers) / q.number_count if q.number_count >= 2 else _NAN,
                _ordered_matches(q.token_mask, t.tokens) / q.text.count,
                _match_span(shared, t.tokens),
            )
        start = end
    return {name: result[:, i] for i, name in enumerate(FEATURE_NAMES)}
