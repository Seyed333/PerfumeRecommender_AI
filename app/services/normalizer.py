from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

_ID_RE = re.compile(r'(?:-|p=)(\d+)(?:\.html|&|$)')
_WHITESPACE_RE = re.compile(r'\s+')
_NON_WORD_RE = re.compile(r'[^\w\s\-\u0600-\u06FF]+', re.UNICODE)

COUNT_MULTIPLIERS = {'k': 1_000, 'm': 1_000_000}

GENDER_ALIASES = {
    'men': 'male', 'man': 'male', 'male': 'male', 'm': 'male', 'آقایان': 'male', 'مردانه': 'male',
    'women': 'female', 'woman': 'female', 'female': 'female', 'f': 'female', 'بانوان': 'female', 'زنانه': 'female',
    'unisex': 'unisex', 'یونیسکس': 'unisex', 'مشترک': 'unisex', 'any': 'any',
    'more male': 'more_male', 'more_male': 'more_male', 'more female': 'more_female', 'more_female': 'more_female',
}

SEASON_ALIASES = {
    'spring': 'spring', 'بهار': 'spring', 'تابستان': 'summer', 'summer': 'summer',
    'fall': 'fall', 'autumn': 'fall', 'پاییز': 'fall', 'winter': 'winter', 'زمستان': 'winter', 'any': 'any',
}

SITUATION_ALIASES = {
    'روز': 'day', 'day': 'day', 'daily': 'day', 'night': 'night', 'شب': 'night',
    'office': 'office', 'work': 'office', 'محل کار': 'office', 'date': 'date', 'party': 'party',
    'formal': 'formal', 'casual': 'casual', 'gym': 'gym', 'outdoor': 'outdoor', 'gift': 'gift', 'any': 'any',
}

NOISY_ACCORDS = {
    '', 'loading...', 'loading', 'tracking perfumessee who loves this fragrance', 'tracking perfumes',
    'see who loves this fragrance', 'perfume pyramid', 'main accords', 'show votes', 'show vote',
}


def normalize_text(value: Any) -> str:
    if value is None:
        return ''
    text = str(value)
    text = unicodedata.normalize('NFKC', text)
    text = text.replace('\u200c', ' ')
    text = _NON_WORD_RE.sub(' ', text.lower())
    text = _WHITESPACE_RE.sub(' ', text).strip()
    return text


def clean_token(value: Any) -> str:
    return normalize_text(value)


def clean_list(values: Optional[Iterable[Any]]) -> List[str]:
    if not values:
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for value in values:
        if isinstance(value, dict):
            value = value.get('name') or value.get('text') or value.get('title') or value.get('url')
        token = clean_token(value)
        if token and token not in seen and token not in NOISY_ACCORDS:
            seen.add(token)
            out.append(token)
    return out


def parse_count(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return 0.0
        return float(value)
    text = str(value).strip().lower().replace(',', '')
    if not text:
        return 0.0
    multiplier = 1.0
    suffix = text[-1]
    if suffix in COUNT_MULTIPLIERS:
        multiplier = COUNT_MULTIPLIERS[suffix]
        text = text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return 0.0


def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip().replace(',', '')
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def extract_fragrantica_id(obj: Any) -> Optional[int]:
    if obj is None:
        return None
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        for key in ('id', 'f_id', 'fragrantica_id'):
            if obj.get(key) is not None:
                found = extract_fragrantica_id(obj.get(key))
                if found is not None:
                    return found
        url = obj.get('url') or obj.get('fragrantica_url')
        return extract_fragrantica_id(url)
    text = str(obj)
    if text.isdigit():
        return int(text)
    match = _ID_RE.search(text)
    if match:
        return int(match.group(1))
    return None


def normalize_gender(value: Any) -> Optional[str]:
    token = clean_token(value).replace('-', ' ').replace('_', ' ')
    return GENDER_ALIASES.get(token, token or None)


def normalize_season(value: Any) -> Optional[str]:
    token = clean_token(value)
    return SEASON_ALIASES.get(token, token or None)


def normalize_situation(value: Any) -> Optional[str]:
    token = clean_token(value)
    return SITUATION_ALIASES.get(token, token or None)


def weighted_fraction(counts: Dict[str, Any], key: str) -> float:
    total = sum(parse_count(v) for v in counts.values()) if counts else 0.0
    if total <= 0:
        return 0.0
    return parse_count(counts.get(key)) / total


def squash01(x: float, scale: float = 1.0) -> float:
    if x <= 0:
        return 0.0
    return float(1.0 - math.exp(-x / max(scale, 1e-9)))


def cosine_from_normalized_dot(dot: float) -> float:
    # Convert cosine [-1, 1] to [0, 1]. Embeddings are usually normalized.
    return max(0.0, min(1.0, (dot + 1.0) / 2.0))


def jaccard(a: Sequence[str] | Set[str], b: Sequence[str] | Set[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def top_n_dict(scores: Dict[int, float], n: int) -> Dict[int, float]:
    return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:n])
