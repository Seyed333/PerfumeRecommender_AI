from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator


Gender = Literal['female', 'male', 'unisex', 'more_female', 'more_male', 'any']
Season = Literal['spring', 'summer', 'fall', 'autumn', 'winter', 'any']
Situation = Literal[
    'day', 'night', 'office', 'date', 'party', 'formal', 'casual', 'gym', 'outdoor', 'gift', 'any'
]


class PerfumeRef(BaseModel):
    fragrantica_id: Optional[int] = Field(default=None, description='Fragrantica perfume id, if known.')
    url: Optional[str] = Field(default=None, description='Fragrantica perfume URL, if id is unknown.')
    name: Optional[str] = Field(default=None, description='Perfume name for fuzzy/semantic matching.')
    weight: float = Field(default=1.0, ge=0.0, le=10.0)


class RecommendRequest(BaseModel):
    user_id: Optional[int] = Field(default=None, description='Optional existing Fragrantica user id in UserDetails.')
    gender: Optional[Gender] = Field(default=None)
    age_interval: Optional[Tuple[int, int]] = Field(default=None, description='Optional age interval. Used only if you later add age data.')

    interested_notes: List[str] = Field(default_factory=list)
    disliked_notes: List[str] = Field(default_factory=list)
    desired_scent: List[str] = Field(default_factory=list, description='Desired accords / olfactory family / free text.')
    main_accords: List[str] = Field(default_factory=list)
    preferred_designers: List[str] = Field(default_factory=list)
    avoid_designers: List[str] = Field(default_factory=list)

    usage_situation: Optional[Situation] = None
    usage_season: List[Season] = Field(default_factory=list)
    price_min: Optional[float] = Field(default=None, ge=0)
    price_max: Optional[float] = Field(default=None, ge=0)

    perfumes_like: List[PerfumeRef] = Field(default_factory=list)
    perfumes_have: List[PerfumeRef] = Field(default_factory=list)
    perfumes_want: List[PerfumeRef] = Field(default_factory=list)
    perfumes_had: List[PerfumeRef] = Field(default_factory=list)
    perfumes_tested: List[PerfumeRef] = Field(default_factory=list)
    perfumes_dislike: List[PerfumeRef] = Field(default_factory=list)

    exclude_already_known: bool = Field(
        default=True,
        description='Exclude perfumes supplied in like/have/want/had/tested from final recommendations.',
    )
    limit: int = Field(default=10, ge=1, le=50)
    debug: bool = Field(default=False, description='Return internal score components and matched signals.')

    @field_validator(
        'interested_notes', 'disliked_notes', 'desired_scent', 'main_accords', 'preferred_designers',
        'avoid_designers', mode='before'
    )
    @classmethod
    def coerce_str_list(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return value


class VolumeOffer(BaseModel):
    volume: Optional[str] = None
    price: Optional[float] = None
    is_in_stock: Optional[bool] = None
    is_purchasable: Optional[bool] = None


class Recommendation(BaseModel):
    rank: int
    f_id: int = Field(description='Fragrantica perfume id.')
    product_id: Optional[int] = Field(default=None, description='Warehouse/product id.')
    name_en: Optional[str] = None
    name_fa: Optional[str] = None
    fragrantica_name: Optional[str] = None
    brand: Optional[str] = None
    designer: Optional[str] = None
    sex: Optional[str] = None
    url: Optional[str] = None
    image: Optional[str] = None
    price_min: Optional[float] = None
    price_max: Optional[float] = None
    stock_quantity: Optional[int] = None
    volumes: List[VolumeOffer] = Field(default_factory=list)

    @field_validator('volumes', mode='before')
    @classmethod
    def drop_invalid_volume_rows(cls, value: Any) -> List[Any]:
        if not value:
            return []
        if isinstance(value, dict):
            return [value]
        if isinstance(value, list):
            return [row for row in value if row is not None and isinstance(row, (dict, VolumeOffer))]
        return []

    score: float
    content_score: float
    collaborative_score: float
    profile_score: float
    popularity_score: float
    availability_score: float
    confidence: Literal['high', 'medium', 'low']
    reasons: List[str]
    debug: Optional[Dict[str, Any]] = None


class RecommendResponse(BaseModel):
    recommendations: List[Recommendation]
    request_summary: Dict[str, Any]
    fallback_used: bool = False
    artifact_version: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal['ok', 'degraded']
    artifacts_loaded: bool
    artifact_dir: str
    details: Dict[str, Any] = Field(default_factory=dict)
