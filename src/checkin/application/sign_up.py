from __future__ import annotations

import uuid

import numpy as np
from chromadb.api.types import IncludeEnum
from infra.detector import FaceDetector
from infra.detector import FaceDetectorInput
from infra.embedding import FaceEmbedding
from infra.embedding import FaceEmbeddingInput
from infra.face_validator.service import FaceValidatorInput
from infra.face_validator.service import FaceValidatorService
from shared.base import BaseModel
from shared.base import BaseService
from shared.chromadb import ChromaDB
from shared.chromadb import ChromaDBInput
from shared.exceptions import FaceDetectorException
from shared.exceptions import FaceExistsException
from shared.exceptions import FaceValidateException
from shared.logging import get_logger
from shared.pg import SQLDatabase as Database
from shared.pg import User
from shared.settings import Settings
from shared.utils import _convert_str_to_list

logger = get_logger(__name__)


class SignUpInput(BaseModel):
    image: np.ndarray
    user_name: str
    phone: str
    email: str


class SignUpOutput(BaseModel):
    status: bool
    message: str | None = None


class SignUpService(BaseService):
    settings: Settings

    """
    This class encapsulates the whole pipeline for processing an image:
      1. Face detection
      2. Face validation
      3. Embedding extraction
      4, 5. Checking existence in Chromadb and saving if necessary.
      6. Save to Postgres
    """
    @property
    def _get_face_detector(self) -> FaceDetector:
        return FaceDetector(settings=self.settings)

    @property
    def _get_face_embedding(self) -> FaceEmbedding:
        return FaceEmbedding(settings=self.settings)

    @property
    def _get_face_validator(self) -> FaceValidatorService:
        return FaceValidatorService(settings=self.settings)

    @property
    def _vector_db(self):
        return ChromaDB(settings=self.settings)

    @property
    def _db(self):
        return Database(
            host=self.settings.postgres.host,
            db=self.settings.postgres.db,
            username=self.settings.postgres.username,
            password=self.settings.postgres.password,
        )

    def process(self, inputs: SignUpInput) -> SignUpOutput:
        try:
            det_output = self._get_face_detector.process(
                inputs=FaceDetectorInput(
                    image=inputs.image,
                ),
            )
        except Exception as e:
            logger.error(f'Failed to process face Detect model: {e}')
            return SignUpOutput(status=False)
        if not det_output.bboxes or not det_output.kpss:
            raise FaceDetectorException('No Face Detected !!!')

        # 2. Face validation
        try:
            val_output = self._get_face_validator.process(
                inputs=FaceValidatorInput(
                    bboxes=np.array(det_output.bboxes),
                    kpss=np.array(det_output.kpss[0]),
                ),
            )
        except Exception as e:
            logger.error(f'Failed to process face Validator model: {e}')
            return SignUpOutput(status=False)
        if not val_output:
            raise FaceValidateException('Face not satisfied !!!')

        # 3. Embedding extraction
        try:
            embed_output = self._get_face_embedding.process(
                inputs=FaceEmbeddingInput(
                    image=inputs.image,
                    kpps=np.array(det_output.kpss[0]),
                ),
            )
        except Exception as e:
            logger.error(f'Failed to process face FaceEmbedding model: {e}')
            raise e  # stop and display full error message

        # 4. Checking existence in Chromadb and saving if necessary.
        # Change the embedding to list type, the response currently is a string
        embeddings = _convert_str_to_list(embed_output.embedding)

        # Check exitence in Chromadb
        try:
            query_result = self._vector_db.collection.query(
                query_embeddings=[embeddings],
                n_results=1,
                include=[IncludeEnum.distances],
            )
        except Exception as e:
            logger.error(f'Failed to get embedding from Chromadb model: {e}')
            raise e

        try:
            distances = query_result.get('distances')
        except Exception as e:
            logger.error(f'Failed to get distances from Chromadb model: {e}')
            raise e

        threshold = self.settings.embedding_thresh
        # If the distance is lower than the threshold
        if distances and distances[0]:
            min_distance = distances[0][0]
            if min_distance < threshold:
                raise FaceExistsException(
                    f"Face already exists (similarity={1 - min_distance:.2f})",
                )

        user_id = str(uuid.uuid4())

        # Save to Postgres
        try:
            database = self._db
            with database.get_session() as session:
                # add user
                datamodel = User(
                    id=user_id,
                    user_name=inputs.user_name,
                    email=inputs.email,
                    phone=inputs.phone,
                )
                database.insert_user(session, datamodel)
            logger.info(
                f"Added new user {user_id} with user_name={inputs.user_name} to Postgres",
            )

        except Exception as e:
            logger.error(f'Failed to save user to Postgres: {e}')
            raise e

        # Save to Chromadb
        try:
            self._vector_db.add(
                inputs=ChromaDBInput(
                    embedding=embeddings,
                    id=user_id,
                ),
            )
            logger.info(f"Added new embedding for user {user_id}")
        except Exception as e:
            logger.error(f"Failed to save embedding to ChromaDB: {e}")
            raise e

        return SignUpOutput(status=True, message='Registration successful')
