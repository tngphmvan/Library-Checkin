from __future__ import annotations

from typing import Any

import numpy as np
import requests  # type: ignore
from shared.base import BaseModel
from shared.base import BaseService
from shared.logging import get_logger
from shared.settings import Settings
logger = get_logger(__name__)


class FaceLandMarkInput(BaseModel):
    image: np.ndarray
    bbox: list


class FaceLandMarkOutput(BaseModel):
    pred: Any


class FaceLandMark(BaseService):
    settings: Settings

    def process(self, inputs: FaceLandMarkInput) -> FaceLandMarkOutput:
        payload = {
            'img': inputs.image.tolist(),
            'bbox': inputs.bbox,
        }
        response = requests.post(
            str(self.settings.host_landmark), json=payload,
        )
        return FaceLandMarkOutput(pred=response.json()['info'])
