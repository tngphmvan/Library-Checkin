from __future__ import annotations

from typing import Any

import numpy as np
import requests  # type: ignore
from shared.base import BaseModel
from shared.base import BaseService
from shared.settings import Settings


class FaceEmbeddingInput(BaseModel):
    image: np.ndarray
    kpps: np.ndarray


class FaceEmbeddingOutput(BaseModel):
    embedding: Any


class FaceEmbedding(BaseService):
    settings: Settings

    def process(self, inputs: FaceEmbeddingInput) -> FaceEmbeddingOutput:
        payload = {
            'image': inputs.image.tolist(),
            'landmarks': inputs.kpps.tolist(),
        }
        response = requests.post(str(self.settings.host_embedding), json=payload)
        return FaceEmbeddingOutput(embedding=response.json()['info'])
