from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.logging_config import configure_logging
from app.schemas import HealthResponse, RecommendRequest, RecommendResponse
from app.services.recommender import get_recommender

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_recommender().load()
    except Exception as exc:  # keep API alive so /health explains the issue
        logger.exception('Failed to load recommender artifacts: %s', exc)
    yield


app = FastAPI(
    title='Precise Perfume Recommender API',
    version='1.0.0',
    description='Hybrid content + collaborative perfume recommender with warehouse-only recommendations.',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.get('/health', response_model=HealthResponse)
def health() -> HealthResponse:
    recommender = get_recommender()
    details = recommender.health()
    loaded = bool(details.get('loaded'))
    return HealthResponse(
        status='ok' if loaded else 'degraded',
        artifacts_loaded=loaded,
        artifact_dir=str(settings.artifact_dir),
        details=details,
    )


@app.post('/recommend', response_model=RecommendResponse)
def recommend(request: RecommendRequest) -> RecommendResponse:
    try:
        response = get_recommender().recommend(request)
        if not response.recommendations:
            raise HTTPException(status_code=503, detail='No available warehouse perfume found. Check stock data.')
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception('Recommendation failed: %s', exc)
        raise HTTPException(status_code=500, detail=f'Recommendation failed: {exc}') from exc


@app.post('/admin/reload', response_model=HealthResponse)
def reload_artifacts() -> HealthResponse:
    recommender = get_recommender()
    recommender.load()
    details = recommender.health()
    return HealthResponse(
        status='ok' if details.get('loaded') else 'degraded',
        artifacts_loaded=bool(details.get('loaded')),
        artifact_dir=str(settings.artifact_dir),
        details=details,
    )
