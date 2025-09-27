from __future__ import annotations

from dotenv import find_dotenv
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

from .models import DetectorSettings
from .models import EmbeddingSettings
from .models import FaceAlignSettings
from .models import FaceLandmarkSettings
# test in local
load_dotenv(find_dotenv('.env'), override=True)


class Settings(BaseSettings):
    embedding: EmbeddingSettings
    face_align: FaceAlignSettings
    detector: DetectorSettings
    landmark: FaceLandmarkSettings

    class Config:
        env_nested_delimiter = '__'
