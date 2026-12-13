from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd


_WORDS = re.compile(r"[a-zа-я0-9]+")
_NUMBERS = re.compile(r"[0-9]+")
_LATIN = re.compile(r"[a-z]")
_CYRILLIC = re.compile(r"[а-я]")
_RUSSIAN_WORD = re.compile(r"[а-я]+\Z")
_RUSSIAN_ENDING = re.compile(
    r"(?:иями|ами|ями|ыми|ими|ого|его|ому|ему|иях|иям|ий|ый|ой|"
    r"ая|яя|ое|ее|ые|ие|ую|юю|ых|их|ым|им|ей|ов|ев|ам|ям|ах|ях|"
    r"ом|ем|а|я|ы|и|о|е|у|ю|ь)$"
)
_ENGLISH_KEYS = "`qwertyuiop[]asdfghjkl;'zxcvbnm,."
_RUSSIAN_KEYS = "ёйцукенгшщзхъфывапролджэячсмитьбю"
_EN_TO_RU = str.maketrans(_ENGLISH_KEYS, _RUSSIAN_KEYS.replace("ё", "е"))
_RU_TO_EN = str.maketrans(_RUSSIAN_KEYS, _ENGLISH_KEYS)

FEATURE_NAMES = (
    "text_query_tokens",
    "text_title_tokens",
    "text_exact",
    "text_phrase",
    "text_title_starts_query",
    "text_query_coverage",
    "text_title_coverage",
    "text_stem_coverage",
    "text_prefix_coverage",
    "text_number_coverage",
    "text_number_conflict",
    "text_keyboard_coverage",
)


@dataclass(frozen=True, slots=True)
class _Text:
    plain: str
    count: int
    words: frozenset[str]
    stems: frozenset[str]
    prefixes: frozenset[str]
    numbers: frozenset[str]
    script: int


_EMPTY_SET: frozenset[str] = frozenset()
_EMPTY = _Text("", 0, _EMPTY_SET, _EMPTY_SET, _EMPTY_SET, _EMPTY_SET, 0)
_MISSING = np.nan


def _clean(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().replace("[скрыто]", " ")


@lru_cache(maxsize=32_768)
def _stem(word: str) -> str:
    if len(word) >= 4 and _RUSSIAN_WORD.fullmatch(word):
        ending = _RUSSIAN_ENDING.search(word, 3)
        if ending:
            return word[: ending.start()]
    return word


def _parts(value: str) -> _Text:
    tokens = _WORDS.findall(_clean(value).replace("ё", "е"))
    if not tokens:
        return _EMPTY
    plain = f" {' '.join(tokens)} "
    words = frozenset(tokens)
    stems = frozenset(map(_stem, words))
    prefixes = frozenset(word[:4] for word in stems if len(word) >= 4 and word.isalpha())
    numbers = frozenset(_NUMBERS.findall(plain))
    script = bool(_LATIN.search(plain)) | (bool(_CYRILLIC.search(plain)) << 1)
    return _Text(plain, len(tokens), words, stems, prefixes, numbers, script)


# Queries repeat across most rows of a search. Separate caches keep common queries
# from being evicted by the larger stream of titles. Their size is bounded.
_query_parts = lru_cache(maxsize=8_192)(_parts)
_title_parts = lru_cache(maxsize=16_384)(_parts)


@lru_cache(maxsize=8_192)
def _keyboard_words(value: str, script: int) -> frozenset[str]:
    mapping = _EN_TO_RU if script == 1 else _RU_TO_EN
    corrected = _clean(value).translate(mapping).replace("ё", "е")
    return frozenset(word for word in _WORDS.findall(corrected) if not word.isdecimal())


def text_features(query: pd.Series, title: pd.Series) -> dict[str, np.ndarray]:
    if len(query) != len(title):
        raise ValueError("За каждой строкой запроса должен идти соответствующий заголовок")
    result = np.full((len(query), len(FEATURE_NAMES)), _MISSING, dtype=np.float32)
    for row, (query_value, title_value) in enumerate(zip(query.to_numpy(), title.to_numpy())):
        q = _query_parts(query_value) if isinstance(query_value, str) else _EMPTY
        t = _title_parts(title_value) if isinstance(title_value, str) else _EMPTY
        if q.count and t.count:
            shared = len(q.words & t.words)
            number_matches = len(q.numbers & t.numbers)
            keyboard_coverage = _MISSING
            if q.script in (1, 2) and t.script & (q.script ^ 3):
                alternate = _keyboard_words(query_value, q.script)
                if alternate:
                    keyboard_coverage = len(alternate & t.words) / len(alternate)
            result[row] = (
                q.count,
                t.count,
                q.plain == t.plain,
                q.plain in t.plain,
                t.plain.startswith(q.plain),
                shared / len(q.words),
                shared / len(t.words),
                len(q.stems & t.stems) / len(q.stems),
                len(q.prefixes & t.prefixes) / len(q.prefixes) if q.prefixes else _MISSING,
                number_matches / len(q.numbers) if q.numbers else _MISSING,
                not number_matches if q.numbers and t.numbers else _MISSING,
                keyboard_coverage,
            )
        else:
            result[row, 0] = q.count or _MISSING
            result[row, 1] = t.count or _MISSING
    return {name: result[:, i] for i, name in enumerate(FEATURE_NAMES)}
