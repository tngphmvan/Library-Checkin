from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import requests  # type: ignore
from shared.base import BaseModel
from shared.base import BaseService
from shared.settings import Settings


class FaceDetectorInput(BaseModel):
    image: np.ndarray


class FaceDectorOutput(BaseModel):
    bboxes: list
    kpss: list


class FaceDetector(BaseService):
    settings: Settings

    def process(self, inputs: FaceDetectorInput) -> FaceDectorOutput:
        _, buffer = cv2.imencode('.jpg', inputs.image)
        file_bytes = BytesIO(buffer.tobytes())
        file_bytes.name = 'image.jpg'
        files = {'file': (file_bytes.name, file_bytes, 'image/jpeg')}
        response = requests.post(str(self.settings.host_detector), files=files)

        return FaceDectorOutput(
            bboxes=response.json()['info']['bboxes'],
            kpss=response.json()['info']['landmarks'],
        )
