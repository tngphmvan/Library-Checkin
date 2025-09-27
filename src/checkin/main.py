from __future__ import annotations

from api.helpers import LoggingMiddleware
from api.routers.checkin import checkin
from api.routers.sign_up import sign_up_endpoint
from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from shared.logging import get_logger
from shared.logging import setup_logging

setup_logging(json_logs=False)
logger = get_logger('api')

app = FastAPI(title='Checkin API - AI Face Checkin', version='2.0.0')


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
    checkin,
)
app.include_router(
    sign_up_endpoint,
)
