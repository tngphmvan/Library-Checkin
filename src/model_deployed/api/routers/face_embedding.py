from __future__ import annotations

import numpy as np
from api.helpers.exception_handler import ExceptionHandler
from api.helpers.exception_handler import ResponseMessage
from api.models.face_embedding import APIInput
from api.models.face_embedding import APIOutput
from fastapi import APIRouter
from fastapi import Body
from fastapi import status
from fastapi.encoders import jsonable_encoder
from infra.face_embedding import FaceEmbeddingModel
from infra.face_embedding import FaceEmbeddingModelInput
from shared.logging import get_logger
from shared.utils import get_settings
face_embedding = APIRouter(prefix='/v1')
logger = get_logger(__name__)
settings = get_settings()
# Initialize logger and ExceptionHandler

# Initialize the face embedding model
try:
    logger.info('Initializing face embedding model !!')
    face_embedding_service = FaceEmbeddingModel(settings=settings)
except Exception as e:
    logger.error(f'Failed to initialize face embedding model: {e}')
    raise e  # stop and display full error message

# Define API input


@face_embedding.post(
    '/embedding',
    response_model=APIOutput,
    responses={
        status.HTTP_200_OK: {
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.SUCCESS,
                        'info': {
                            'face_embedding': [],
                        },
                    },
                },
            },
        },
        status.HTTP_400_BAD_REQUEST: {
            'description': 'Bad Request - message is required',
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.BAD_REQUEST,
                    },
                },
            },
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            'description': 'Internal Server Error - Error during init conversation',
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.INTERNAL_SERVER_ERROR,
                    },
                },
            },
        },
        status.HTTP_422_UNPROCESSABLE_ENTITY: {
            'description': 'Unprocessable Entity - Format is not supported',
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.UNPROCESSABLE_ENTITY,
                    },
                },
            },
        },
        status.HTTP_404_NOT_FOUND: {
            'description': 'Destination Not Found',
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.NOT_FOUND,
                    },
                },
            },
        },
    },
)
async def face_embed(inputs: APIInput = Body(...)):
    exception_handler = ExceptionHandler(
        logger=logger.bind(), service_name=__name__,
    )
    if inputs is None or not inputs.image or not inputs.landmarks:
        return exception_handler.handle_bad_request(
            'Invalid image data',
            jsonable_encoder(inputs),
        )
    try:
        # Extract embedding
        logger.info('Processing face embedding...')
        logger.info(
            'np.array(inputs.image)',
            shape=np.array(inputs.image).shape,
        )
        embedding = face_embedding_service.process(
            inputs=FaceEmbeddingModelInput(
                image=np.array(inputs.image, dtype=np.uint8),
                kps=np.array(inputs.landmarks, dtype=np.float64),
            ),
        )
        logger.info('Face embedding extracted successfully.')
        return exception_handler.handle_success(jsonable_encoder(str(embedding.embedding)))
    except Exception as e:
        logger.exception(
            f'Exception occurred while processing face embedding: {e}',
        )
        return exception_handler.handle_exception(
            'Failed to process face embedding',
            jsonable_encoder({}),
        )
