from __future__ import annotations

from dotenv import find_dotenv
from dotenv import load_dotenv
from pydantic import HttpUrl
from pydantic_settings import BaseSettings

from .models import ChromaDB
from .models import PostgresSettings
# test in local
load_dotenv(find_dotenv('.env'), override=True)


class Settings(BaseSettings):
    host_embedding: HttpUrl
    host_detector: HttpUrl
    host_landmark: HttpUrl

    postgres: PostgresSettings
    chromadb: ChromaDB

    embedding_thresh: float = 0.4
    face_align_thresh: float = 20

    class Config:
        env_nested_delimiter = '__'
