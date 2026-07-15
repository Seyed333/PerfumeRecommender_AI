from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .availability import availability_score
from .normalizer import clean_list, clean_token, normalize_gender, normalize_season, parse_count, safe_float


def _overlap_score(wanted: Iterable[str], actual: Iterable[str]) -> Tuple[float, List[str]]:
    wanted_set = set(clean_list(wanted))
    actual_set = set(clean_list(actual))
    if not wanted_set:
        return 0.0, []
    matched = sorted(wanted_set & actual_set)
    return len(matched) / max(1, len(wanted_set)), matched


def _gender_score(input_gender: Optional[str], profile: Dict[str, Any]) -> float:
    if not input_gender or input_gender == 'any':
        return 0.5
    target = normalize_gender(input_gender)
    sex = normalize_gender(profile.get('sex'))
    if sex == target:
        return 1.0
    if sex == 'unisex' or target == 'unisex':
        return 0.82
    gender_scores = profile.get('gender_scores') or {}
    if target in gender_scores:
        return min(1.0, 0.35 + gender_scores[target])
    return 0.15


def _season_score(input_seasons: Iterable[str], profile: Dict[str, Any]) -> Tuple[float, List[str]]:
    seasons = [normalize_season(s) for s in input_seasons if s and s != 'any']
    seasons = [s for s in seasons if s]
    if not seasons:
        return 0.5, []
    scores = profile.get('season_scores') or {}
    vals = [float(scores.get(s, 0.0)) for s in seasons]
    matched = [s for s in seasons if scores.get(s, 0.0) >= 0.20]
    return min(1.0, max(vals) if vals else 0.0), matched


def _situation_score(situation: Optional[str], profile: Dict[str, Any]) -> float:
    if not situation or situation == 'any':
        return 0.5
    situation = clean_token(situation)
    scores = profile.get('season_scores') or {}
    accords = set(profile.get('main_accords') or []) | set(profile.get('categories') or []) | {profile.get('olfactory') or ''}
    if situation == 'day':
        return float(scores.get('day', 0.0)) or 0.45
    if situation == 'night':
        return float(scores.get('night', 0.0)) or 0.45
    # Heuristics for situations that are not explicit in Fragrantica.
    fresh_tokens = {'fresh', 'citrus', 'green', 'aquatic', 'aromatic', 'خنک', 'معتدل'}
    sweet_tokens = {'sweet', 'vanilla', 'amber', 'warm spicy', 'woody', 'oriental', 'gourmand'}
    if situation in {'office', 'formal'}:
        base = 0.35 + 0.35 * float(scores.get('day', 0.0))
        if accords & fresh_tokens:
            base += 0.20
        if profile.get('sillage_score', 0.0) > 0.75:
            base -= 0.15
        return max(0.0, min(1.0, base))
    if situation in {'date', 'party'}:
        base = 0.35 + 0.30 * float(scores.get('night', 0.0))
        if accords & sweet_tokens:
            base += 0.25
        if profile.get('sillage_score', 0.0) > 0.55:
            base += 0.10
        return max(0.0, min(1.0, base))
    if situation in {'gym', 'outdoor', 'casual'}:
        base = 0.35 + 0.35 * float(scores.get('day', 0.0))
        if accords & fresh_tokens:
            base += 0.25
        return max(0.0, min(1.0, base))
    return 0.5


def _price_score(price_min: Optional[float], price_max: Optional[float], product: Dict[str, Any]) -> float:
    if price_min is None and price_max is None:
        return 0.5
    pmin = safe_float(product.get('price_min'))
    pmax = safe_float(product.get('price_max')) or pmin
    if pmin is None and pmax is None:
        return 0.25
    pmin = pmin if pmin is not None else pmax
    pmax = pmax if pmax is not None else pmin
    low = price_min if price_min is not None else 0.0
    high = price_max if price_max is not None else float('inf')
    if pmax >= low and pmin <= high:
        return 1.0
    if price_max is not None and pmin is not None and pmin > price_max:
        return max(0.0, 1.0 - (pmin - price_max) / max(price_max, 1.0))
    if price_min is not None and pmax is not None and pmax < price_min:
        return max(0.0, 1.0 - (price_min - pmax) / max(price_min, 1.0))
    return 0.25


def popularity_score(profile: Dict[str, Any]) -> float:
    vote_value = float(profile.get('vote_value') or 0.0)
    vote_count = float(profile.get('vote_count') or 0.0)
    love_like = float(profile.get('love_like_ratio') or 0.0)
    rating_part = max(0.0, min(1.0, vote_value / 5.0))
    count_part = max(0.0, min(1.0, math.log1p(vote_count) / math.log1p(5000)))
    return max(0.0, min(1.0, 0.45 * rating_part + 0.25 * count_part + 0.30 * love_like))


def profile_fit_score(request: Any, profile: Dict[str, Any], product: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    note_score, matched_notes = _overlap_score(request.interested_notes, profile.get('all_notes') or [])
    accord_score, matched_accords = _overlap_score(
        list(request.desired_scent) + list(request.main_accords),
        list(profile.get('main_accords') or []) + list(profile.get('categories') or []) + [profile.get('olfactory') or ''],
    )
    disliked_score, disliked_matches = _overlap_score(request.disliked_notes, profile.get('all_notes') or [])
    designer_score, matched_designers = _overlap_score(request.preferred_designers, [profile.get('designer') or product.get('brand') or ''])
    avoid_designer_score, avoided_designers = _overlap_score(request.avoid_designers, [profile.get('designer') or product.get('brand') or ''])
    gender = _gender_score(request.gender, profile)
    season, matched_seasons = _season_score(request.usage_season, profile)
    situation = _situation_score(request.usage_situation, profile)
    price = _price_score(request.price_min, request.price_max, product)

    positive = (
        0.22 * gender
        + 0.18 * season
        + 0.14 * situation
        + 0.18 * max(note_score, 0.5 if not request.interested_notes else 0.0)
        + 0.14 * max(accord_score, 0.5 if not (request.desired_scent or request.main_accords) else 0.0)
        + 0.07 * max(designer_score, 0.5 if not request.preferred_designers else 0.0)
        + 0.07 * price
    )
    penalty = 0.55 * disliked_score + 0.55 * avoid_designer_score
    final = max(0.0, min(1.0, positive - penalty))
    evidence = {
        'matched_notes': matched_notes,
        'matched_accords': matched_accords,
        'matched_designers': matched_designers,
        'matched_seasons': matched_seasons,
        'disliked_matches': disliked_matches,
        'avoided_designers': avoided_designers,
        'gender_score': gender,
        'season_score': season,
        'situation_score': situation,
        'price_score': price,
        'penalty': penalty,
    }
    return final, evidence


def total_score(
    *,
    content: float,
    collaborative: float,
    profile: float,
    popularity: float,
    availability: float,
    weights: Dict[str, float],
    has_collab_signal: bool,
) -> float:
    active = dict(weights)
    if not has_collab_signal:
        # Move collaborative weight mostly to content and profile when no seed/user data was supplied.
        missing = active.pop('collaborative', 0.0)
        active['content'] = active.get('content', 0.0) + 0.65 * missing
        active['profile'] = active.get('profile', 0.0) + 0.35 * missing
    denom = sum(active.values()) or 1.0
    return max(0.0, min(1.0, (
        active.get('content', 0.0) * content
        + active.get('collaborative', 0.0) * collaborative
        + active.get('profile', 0.0) * profile
        + active.get('popularity', 0.0) * popularity
        + active.get('availability', 0.0) * availability
    ) / denom))


def confidence_label(score: float, signal_count: int) -> str:
    if score >= 0.72 and signal_count >= 3:
        return 'high'
    if score >= 0.45 and signal_count >= 2:
        return 'medium'
    return 'low'


def build_reasons(
    profile: Dict[str, Any],
    profile_evidence: Dict[str, Any],
    source_debug: Dict[str, Any],
    max_reasons: int = 5,
) -> List[str]:
    reasons: List[str] = []
    if source_debug.get('direct_similar'):
        reasons.append('Listed as similar to one of the supplied perfumes.')
    if source_debug.get('similar_user_score', 0.0) > 0:
        reasons.append('Liked or wanted by users with overlapping perfume taste.')
    if source_debug.get('als_score', 0.0) > 0:
        reasons.append('Collaborative item-factor model places it close to your supplied perfumes.')
    if profile_evidence.get('matched_notes'):
        reasons.append('Matches notes: ' + ', '.join(profile_evidence['matched_notes'][:6]) + '.')
    if profile_evidence.get('matched_accords'):
        reasons.append('Matches scent profile: ' + ', '.join(profile_evidence['matched_accords'][:6]) + '.')
    if profile_evidence.get('matched_seasons'):
        reasons.append('Good seasonal fit for: ' + ', '.join(profile_evidence['matched_seasons']) + '.')
    if profile.get('vote_value'):
        reasons.append(f'Community rating {profile.get("vote_value"):.2f}/5 with broad popularity signal.')
    if not reasons:
        reasons.append('Best available warehouse fallback based on overall profile quality and stock availability.')
    return reasons[:max_reasons]


def clean_volume_offers(value: Any) -> List[Dict[str, Any]]:
    """Return only valid volume offer dictionaries.

    Some MongoDB rows may contain sparse arrays like
    [{...}, None, None]. Pydantic rejects those None items when
    building the API response, so we sanitize at the boundary.
    """
    if not value:
        return []
    if isinstance(value, dict):
        rows = [value]
    elif isinstance(value, list):
        rows = value
    else:
        return []

    cleaned: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        cleaned.append({
            'volume': row.get('volume') or row.get('name') or row.get('title'),
            'price': safe_float(row.get('price')),
            'is_in_stock': row.get('is_in_stock') if isinstance(row.get('is_in_stock'), bool) else None,
            'is_purchasable': row.get('is_purchasable') if isinstance(row.get('is_purchasable'), bool) else None,
        })
    return cleaned


def product_to_output_fields(product: Dict[str, Any], profile: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'f_id': int(product.get('f_id') or profile.get('f_id')),
        'product_id': product.get('id'),
        'name_en': product.get('name_en'),
        'name_fa': product.get('name_fa'),
        'fragrantica_name': profile.get('name'),
        'brand': product.get('brand'),
        'designer': profile.get('designer') or product.get('designer'),
        'sex': profile.get('sex') or product.get('sex'),
        'url': product.get('url'),
        'image': product.get('main_image') or product.get('hover_image'),
        'price_min': safe_float(product.get('price_min')),
        'price_max': safe_float(product.get('price_max')),
        'stock_quantity': int(parse_count(product.get('stock_quantity'))) if product.get('stock_quantity') is not None else None,
        'volumes': clean_volume_offers(product.get('volumes')),
    }
