from __future__ import annotations

import numpy as np
from domain.face_validator import FaceValidatorInput
from domain.face_validator import FaceValidatorService
from infra.detector import FaceDetector
from infra.detector import FaceDetectorInput
from infra.embedding import FaceEmbedding
from infra.embedding import FaceEmbeddingInput
from infra.landmark import FaceLandMark
from shared.base import BaseModel
from shared.base import BaseService
from shared.exceptions import FaceValidateException
from shared.logging import get_logger
from shared.settings import Settings

logger = get_logger(__name__)


class CheckinInput(BaseModel):
    image: np.ndarray


class CheckinOutput(BaseModel):
    status: bool


class CheckinService(BaseService):
    settings: Settings

    @property
    def _face_validator(self) -> FaceValidatorService:
        return FaceValidatorService(settings=self.settings)

    @property
    def _get_face_detector(self) -> FaceDetector:
        return FaceDetector(settings=self.settings)

    @property
    def _get_face_embedding(self) -> FaceEmbedding:
        return FaceEmbedding(settings=self.settings)

    @property
    def _get_face_landmark(self) -> FaceLandMark:
        return FaceLandMark(settings=self.settings)

    def process(self, inputs: CheckinInput) -> CheckinOutput:
        # detect face
        try:
            det_output = self._get_face_detector.process(
                inputs=FaceDetectorInput(
                    image=inputs.image,
                ),
            )
        except Exception as e:
            logger.error(f'Failed to process face detection: {e}')
            raise e  # stop and display full error message

        # validate face
        try:
            val_output = self._face_validator.process(
                inputs=FaceValidatorInput(
                    image=inputs.image,
                    bboxes=np.array(det_output.bboxes),
                    kpss=np.array(det_output.kpss[0]),
                ),
            )
            if not val_output.bboxes and not val_output.kpss:
                raise FaceValidateException('Face not satisfied !!!')
        except Exception as e:
            logger.error(f'Failed to validate face: {e}')
            return CheckinOutput(status=False)

        try:
            _ = self._get_face_embedding.process(
                inputs=FaceEmbeddingInput(
                    image=inputs.image,
                    kpps=np.array(det_output.kpss[0]),
                ),
            )  # type: ignore # noqa
        except Exception as e:
            logger.error(f'Failed to process face FaceEmbedding model: {e}')
            raise e  # stop and display full error message

        return CheckinOutput(status=True)
