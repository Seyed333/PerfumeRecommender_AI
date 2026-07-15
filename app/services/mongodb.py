from __future__ import annotations

from functools import lru_cache

from pymongo import MongoClient

from app.config import get_settings


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    settings = get_settings()
    return MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=5000)


def get_database():
    settings = get_settings()
    return get_mongo_client()[settings.mongo_db]
