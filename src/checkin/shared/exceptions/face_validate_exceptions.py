from __future__ import annotations


class FaceDetectorException(Exception):
    def __init__(self, msg: str):
        super().__init__(f'Error tracking event Face Detect: {msg}')


class FaceValidateException(Exception):
    def __init__(self, msg: str):
        super().__init__(f'Error tracking event Face validator: {msg}')
