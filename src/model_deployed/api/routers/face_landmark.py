"""
Implements face landmark service
"""
from __future__ import annotations

import numpy as np
from api.helpers.exception_handler import ExceptionHandler
from api.helpers.exception_handler import ResponseMessage
from api.models.face_landmark import APIInput
from api.models.face_landmark import APIOutput
from fastapi import APIRouter
from fastapi import Body
from fastapi import status
from fastapi.encoders import jsonable_encoder
from infra.face_landmark import FaceLandMark
from infra.face_landmark import FaceLandMarkInput
from shared.logging import get_logger
from shared.utils import get_settings

# Inits logger and exception handler
# Rename the router to avoid conflict
face_landmark_router = APIRouter(prefix='/v1')
logger = get_logger(__name__)
print(type(logger))
settings = get_settings()

# Inits face landmark model
try:
    logger.info('Initialize face landmark model')
    face_landmark_service = FaceLandMark(settings=settings)
except Exception as e:
    logger.error(f"Failed to initialize face landmark service: {e}")
    raise e  # stop and display full error message

# Define API


@face_landmark_router.post(
    '/landmark', response_model=APIOutput, responses={
        status.HTTP_200_OK: {
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.SUCCESS,
                        'info': {
                            'face_angle': [],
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
async def face_landmark(inputs: APIInput = Body(...)):  # Keep the function name as is
    exception_handler = ExceptionHandler(
        logger=logger.bind(), service_name=__name__,
    )
    if inputs is None or not inputs.img or not inputs.bbox:
        return exception_handler.handle_bad_request(
            'Invalid image data',
            jsonable_encoder(inputs),
        )
    try:
        # Extract embedding
        logger.info('Processing face landmark...')
        landmark = face_landmark_service.process(
            inputs=FaceLandMarkInput(
                img=np.array(inputs.img, dtype=np.uint8),
                bbox=inputs.bbox,
            ),
        )
        result = landmark.pred
        logger.info('Face landmark extracted successfully.')
        return exception_handler.handle_success(jsonable_encoder({'face_angle': result}))
    except Exception as e:
        logger.exception(
            f'Exception occurred while processing face landmark: {e}',
        )
        return exception_handler.handle_exception(
            'Failed to process face landmark',
            jsonable_encoder({}),
        )
