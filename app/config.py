from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    mongo_uri: str = Field(default='mongodb://localhost:27017', alias='MONGO_URI')
    mongo_db: str = Field(default='fragrantica', alias='MONGO_DB')

    user_profiles_collection: str = Field(default='UserProfiles', alias='USER_PROFILES_COLLECTION')
    user_details_collection: str = Field(default='UserDetails', alias='USER_DETAILS_COLLECTION')
    perfume_details_collection: str = Field(default='PerfumeDetails', alias='PERFUME_DETAILS_COLLECTION')
    warehouse_collection: str = Field(default='TaghaviPerfumes', alias='WAREHOUSE_COLLECTION')

    artifact_dir: Path = Field(default=Path('./data/artifacts'), alias='ARTIFACT_DIR')
    embedding_model_name: str = Field(
        default='sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
        alias='EMBEDDING_MODEL_NAME',
    )
    reranker_model_name: str = Field(default='BAAI/bge-reranker-v2-m3', alias='RERANKER_MODEL_NAME')
    use_reranker: bool = Field(default=False, alias='USE_RERANKER')

    recommender_topk_retrieve: int = Field(default=500, alias='RECOMMENDER_TOPK_RETRIEVE')
    recommender_max_results: int = Field(default=20, alias='RECOMMENDER_MAX_RESULTS')
    min_available_stock: int = Field(default=1, alias='MIN_AVAILABLE_STOCK')
    max_similar_users: int = Field(default=20000, alias='MAX_SIMILAR_USERS')
    top_similar_users: int = Field(default=500, alias='TOP_SIMILAR_USERS')

    log_level: str = Field(default='INFO', alias='LOG_LEVEL')

    # Base scoring weights. The recommender redistributes missing signal weight at runtime.
    weight_content: float = Field(default=0.40, alias='WEIGHT_CONTENT')
    weight_collaborative: float = Field(default=0.35, alias='WEIGHT_COLLABORATIVE')
    weight_profile: float = Field(default=0.15, alias='WEIGHT_PROFILE')
    weight_popularity: float = Field(default=0.07, alias='WEIGHT_POPULARITY')
    weight_availability: float = Field(default=0.03, alias='WEIGHT_AVAILABILITY')

    # Interaction weights for Fragrantica user fields.
    interaction_weights: Dict[str, float] = {
        'signature_fragrance': 6.0,
        'favorite_fragrances': 5.0,
        'perfumes_want': 4.0,
        'perfumes_have': 3.0,
        'perfumes_had': 2.0,
        'perfumes_test': 1.0,
    }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
