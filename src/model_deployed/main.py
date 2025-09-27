from __future__ import annotations

from api.helpers import LoggingMiddleware
from api.routers.face_detector import face_detector
from api.routers.face_embedding import face_embedding
from api.routers.face_landmark import face_landmark_router
from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from shared.logging import get_logger
from shared.logging import setup_logging

setup_logging(json_logs=False)
logger = get_logger('api')

app = FastAPI(title='Model Deployed API - AI Face Checkin', version='2.0.0')


# add middleware to generate correlation id
app.add_middleware(LoggingMiddleware, logger=logger)
app.add_middleware(CorrelationIdMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(
    face_detector,
)

app.include_router(
    face_embedding,
)

app.include_router(
    face_landmark_router,
)
