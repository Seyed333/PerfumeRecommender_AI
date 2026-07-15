from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from .normalizer import (
    clean_list,
    clean_token,
    extract_fragrantica_id,
    normalize_gender,
    normalize_season,
    parse_count,
    safe_float,
    weighted_fraction,
)


def _note_names(notes: Dict[str, Any], level: str) -> List[str]:
    values = (notes or {}).get(level) or []
    return clean_list(values)


def _opinion_texts(opinions: Dict[str, Any], key: str, max_items: int = 8) -> List[str]:
    rows = (opinions or {}).get(key) or []
    scored: List[Tuple[float, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        text = row.get('text')
        if not text:
            continue
        score = parse_count(row.get('up_vote')) - 0.25 * parse_count(row.get('down_vote'))
        scored.append((score, str(text)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in scored[:max_items]]


def build_perfume_profile(perfume: Dict[str, Any], warehouse: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    warehouse = warehouse or {}
    f_id = extract_fragrantica_id(perfume.get('id')) or extract_fragrantica_id(warehouse.get('f_id'))
    notes = perfume.get('notes') or {}

    top_notes = _note_names(notes, 'top') or clean_list(warehouse.get('top_notes'))
    middle_notes = _note_names(notes, 'middle') or clean_list(warehouse.get('middle_notes'))
    base_notes = _note_names(notes, 'base') or clean_list(warehouse.get('base_notes'))
    all_notes = list(dict.fromkeys(top_notes + middle_notes + base_notes))

    main_accords = clean_list(perfume.get('main_accords'))
    wh_olfactory = clean_token(warehouse.get('olfactory'))
    wh_categories = clean_list(warehouse.get('categories'))
    wh_season = normalize_season(warehouse.get('season'))

    pros = _opinion_texts(perfume.get('opinions') or {}, 'pros')
    cons = _opinion_texts(perfume.get('opinions') or {}, 'cons', max_items=4)

    rating = perfume.get('rating') or {}
    votes = perfume.get('votes') or {}
    when = perfume.get('when_to_wear') or {}
    demographics = perfume.get('demographics') or {}
    performance = perfume.get('performance') or {}

    vote_count = parse_count(votes.get('count'))
    vote_value = safe_float(votes.get('value')) or 0.0
    love_count = parse_count(rating.get('love'))
    like_count = parse_count(rating.get('like'))
    dislike_count = parse_count(rating.get('dislike')) + parse_count(rating.get('hate'))
    opinion_total = love_count + like_count + parse_count(rating.get('ok')) + dislike_count
    love_like_ratio = (love_count + 0.6 * like_count) / opinion_total if opinion_total > 0 else 0.0

    gender_votes = demographics.get('gender') or {}
    gender_scores = {
        'female': weighted_fraction(gender_votes, 'female') + 0.7 * weighted_fraction(gender_votes, 'more_female'),
        'male': weighted_fraction(gender_votes, 'male') + 0.7 * weighted_fraction(gender_votes, 'more_male'),
        'unisex': weighted_fraction(gender_votes, 'unisex'),
        'more_female': weighted_fraction(gender_votes, 'more_female'),
        'more_male': weighted_fraction(gender_votes, 'more_male'),
    }

    season_scores = {
        'winter': weighted_fraction(when, 'winter'),
        'spring': weighted_fraction(when, 'spring'),
        'summer': weighted_fraction(when, 'summer'),
        'fall': weighted_fraction(when, 'fall'),
        'day': weighted_fraction(when, 'day'),
        'night': weighted_fraction(when, 'night'),
    }
    if wh_season:
        season_scores[wh_season] = max(season_scores.get(wh_season, 0.0), 0.75)

    longevity = performance.get('longevity') or {}
    sillage = performance.get('sillage') or {}
    longevity_score = (
        0.20 * weighted_fraction(longevity, 'weak')
        + 0.50 * weighted_fraction(longevity, 'moderate')
        + 0.85 * weighted_fraction(longevity, 'long_lasting')
        + 1.00 * weighted_fraction(longevity, 'eternal')
    )
    sillage_score = (
        0.25 * weighted_fraction(sillage, 'intimate')
        + 0.55 * weighted_fraction(sillage, 'moderate')
        + 0.85 * weighted_fraction(sillage, 'strong')
        + 1.00 * weighted_fraction(sillage, 'enormous')
    )

    direct_similar_ids = []
    for url in perfume.get('similars') or []:
        found = extract_fragrantica_id(url)
        if found is not None:
            direct_similar_ids.append(found)

    designer = clean_token(perfume.get('designer') or warehouse.get('designer') or warehouse.get('brand'))
    sex = normalize_gender(perfume.get('sex') or warehouse.get('sex'))

    text_parts: List[str] = []
    for label, values in [
        ('name', [perfume.get('name'), warehouse.get('name_en'), warehouse.get('name_fa')]),
        ('designer', [designer]),
        ('sex', [sex]),
        ('main accords', main_accords),
        ('olfactory family', [wh_olfactory]),
        ('categories', wh_categories),
        ('top notes', top_notes),
        ('middle notes', middle_notes),
        ('base notes', base_notes),
        ('best seasons', [k for k, v in season_scores.items() if v >= 0.20]),
        ('pros', pros),
        ('cons', cons),
        ('description', [perfume.get('description'), warehouse.get('description')]),
    ]:
        clean_values = [str(v) for v in values if v]
        if clean_values:
            text_parts.append(f'{label}: ' + ', '.join(clean_values))
    profile_text = '\n'.join(text_parts)

    return {
        'f_id': int(f_id) if f_id is not None else None,
        'name': perfume.get('name'),
        'designer': designer,
        'sex': sex,
        'description': perfume.get('description') or warehouse.get('description'),
        'main_accords': main_accords,
        'olfactory': wh_olfactory,
        'categories': wh_categories,
        'top_notes': top_notes,
        'middle_notes': middle_notes,
        'base_notes': base_notes,
        'all_notes': all_notes,
        'pros': pros,
        'cons': cons,
        'vote_count': vote_count,
        'vote_value': vote_value,
        'love_like_ratio': love_like_ratio,
        'gender_scores': gender_scores,
        'season_scores': season_scores,
        'longevity_score': longevity_score,
        'sillage_score': sillage_score,
        'direct_similar_ids': direct_similar_ids,
        'profile_text': profile_text,
    }


def build_query_text(request: Any, seed_profiles: Iterable[Dict[str, Any]]) -> str:
    parts: List[str] = []
    if getattr(request, 'gender', None):
        parts.append(f'user gender preference: {request.gender}')
    if getattr(request, 'usage_situation', None):
        parts.append(f'usage situation: {request.usage_situation}')
    seasons = [s for s in getattr(request, 'usage_season', []) if s and s != 'any']
    if seasons:
        parts.append('usage season: ' + ', '.join(seasons))
    for label, values in [
        ('interested notes', request.interested_notes),
        ('desired scent', request.desired_scent),
        ('main accords', request.main_accords),
        ('preferred designers', request.preferred_designers),
    ]:
        cleaned = clean_list(values)
        if cleaned:
            parts.append(f'{label}: ' + ', '.join(cleaned))
    for profile in seed_profiles:
        text = profile.get('profile_text')
        if text:
            parts.append('liked perfume profile:\n' + text[:2500])
    if not parts:
        parts.append('popular high quality perfume with broad appeal')
    return '\n'.join(parts)
