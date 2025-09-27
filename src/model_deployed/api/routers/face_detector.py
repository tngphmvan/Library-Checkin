from __future__ import annotations

import cv2
import numpy as np
from api.helpers.exception_handler import ExceptionHandler
from api.helpers.exception_handler import ResponseMessage
from api.models.face_detector import APIOutput
from fastapi import APIRouter
from fastapi import File
from fastapi import status
from fastapi import UploadFile
from fastapi.encoders import jsonable_encoder
from infra.face_detector import FaceDetectorModel
from infra.face_detector import FaceDetectorModelInput
from shared.logging import get_logger
from shared.utils import get_settings

face_detector = APIRouter(prefix='/v1')
logger = get_logger(__name__)
settings = get_settings()


try:
    logger.info('Load mode face detector !!!')
    face_detector_model = FaceDetectorModel(settings=settings)
except Exception as e:
    logger.error(f'Failed to initialize face embedding model: {e}')
    raise e  # stop and display full error message


@face_detector.post(
    '/detector',
    response_model=APIOutput,
    responses={
        status.HTTP_200_OK: {
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.SUCCESS,
                        'info': {
                            'bboxes': [1, 1, 1, 1],
                            'landmarks': [1, 1, 1, 1, 1],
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
async def face_detect(file: UploadFile = File(...)):
    """
    Detects faces in the provided input data.

    Args:
        inputs (FaceDetectorInput): The input data for face detection, which includes image information.
    Returns:
        FaceDetectorOutput: The output data containing detected faces and related details.
    Raises:
        HTTPException: If an error occurs during face detection processing.
    """
    # Validate input parameters
    exception_handler = ExceptionHandler(
        logger=logger.bind(), service_name=__name__,
    )
    try:
        # Đọc dữ liệu ảnh từ UploadFile
        contents = await file.read()

        # Chuyển dữ liệu ảnh thành mảng numpy
        nparr = np.frombuffer(contents, np.uint8)

        # Giải mã ảnh thành định dạng OpenCV (BGR)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        return exception_handler.handle_exception(
            e=f'Error while reading file: {e}',
            extra={'file_name': file.filename},
        )

    try:
        # Process image
        response = await face_detector_model.process(
            inputs=FaceDetectorModelInput(
                img=img_array,
            ),
        )
        # handle response
        api_output = APIOutput(
            bboxes=response.bboxes.tolist(),  # type: ignore
            landmarks=response.kpss.tolist(),  # type: ignore
        )
        return exception_handler.handle_success(jsonable_encoder(api_output))
    except Exception as e:
        return exception_handler.handle_exception(
            e=f'Error during face detection: {e}',
            extra={'input': file.filename},
        )
