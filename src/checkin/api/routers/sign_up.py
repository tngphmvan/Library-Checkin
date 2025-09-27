from __future__ import annotations

import re

import cv2
import numpy as np
from api.helpers.exception_handler import ExceptionHandler
from api.helpers.exception_handler import ResponseMessage
from application.sign_up import SignUpInput
from application.sign_up import SignUpService
from fastapi import APIRouter
from fastapi import File
from fastapi import Form
from fastapi import status
from fastapi import UploadFile
from fastapi.encoders import jsonable_encoder
from pydantic import EmailStr
from shared.exceptions import FaceDetectorException
from shared.exceptions import FaceExistsException
from shared.exceptions import FaceValidateException
from shared.logging import get_logger
from shared.pg import SQLDatabase as Database
from shared.utils import get_settings

settings = get_settings()

sign_up_endpoint = APIRouter(prefix='/v1')

logger = get_logger(__name__)

db = Database(
    host=settings.postgres.host,
    db=settings.postgres.db,
    username=settings.postgres.username,
    password=settings.postgres.password,
)


@sign_up_endpoint.post(
    '/sign_up',
    response_model=None,
    responses={
        status.HTTP_200_OK: {
            'content': {
                'application/json': {
                    'example': {
                        'message': ResponseMessage.SUCCESS,
                        'info': {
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
async def sign_up(
    user_name: str = Form(...),
    phone: str = Form(...),
    email: EmailStr = Form(...),
    file: UploadFile = File(...),
):
    # Validate input parameters
    exception_handler = ExceptionHandler(
        logger=logger.bind(), service_name=__name__,
    )

    # Validate phone: must contain exactly 10 digits
    if not re.fullmatch(r'\d{10}', phone):
        return exception_handler.handle_bad_request(
            message='Phone number must contain exactly 10 digits',
            extra={'field': 'phone'},
        )

    # Additional phone validation conditions:
    # 1. Phone must start with a "0"
    if not phone.startswith('0'):
        return exception_handler.handle_bad_request(
            message='Phone number must start with 0',
            extra={'field': 'phone'},
        )

    # 2. Phone must not contain all identical digits (e.g. "0000000000")
    if phone == phone[0] * len(phone):
        return exception_handler.handle_bad_request(
            message='Phone number must not consist of identical digits',
            extra={'field': 'phone'},
        )

    # Email validation is handled automatically by EmailStr
    try:
        with db.sessionmaker() as session:
            # Use the get_users function to check for duplicate email
            existing_email_users = db.get_users(
                session, filter={'email': email},
            )
            if existing_email_users is not None and len(existing_email_users) > 0:
                return exception_handler.handle_bad_request(
                    message='Email already exists!',
                    extra={'field': 'email'},
                )
            # Use the get_users function to check for duplicate phone
            existing_phone_users = db.get_users(
                session, filter={'phone': phone},
            )
            if existing_phone_users is not None and len(existing_phone_users) > 0:
                return exception_handler.handle_bad_request(
                    message='Phone number already exists!',
                    extra={'field': 'phone'},
                )
    except Exception as e:
        return exception_handler.handle_exception(
            e=f'Error while checking duplicates in the database: {e}',
            extra={},
        )

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        logger.error(f'Error while processing the image file: {e}')
        return exception_handler.handle_exception(
            e=f'Error while processing the image file: {e}',
            extra={'file_name': file.filename},
        )

    signup_input = SignUpInput(
        image=img_array,
        user_name=user_name,
        phone=phone,
        email=email,
    )
    try:
        signup_service = SignUpService(settings=settings)
        result = signup_service.process(signup_input)
        return exception_handler.handle_success(jsonable_encoder(result))
    except FaceDetectorException as e:
        return exception_handler.handle_bad_request(
            message=f'No face detected: {e}',
            extra={'face_image': file.filename},
        )
    except FaceValidateException as e:
        return exception_handler.handle_bad_request(
            message=f'Face validation failed: {e}',
            extra={'face_image': file.filename},
        )
    except FaceExistsException as e:
        return exception_handler.handle_bad_request(
            message=f'Face already exists: {e}',
            extra={'face_image': file.filename},
        )
    except Exception as e:
        logger.error(f'Error while processing the request: {e}')
        return exception_handler.handle_exception(
            e=f'Error while processing the request: {e}',
            extra={'file_name': file.filename},
        )
