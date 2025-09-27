from __future__ import annotations


class FaceExistsException(Exception):
    def __init__(self, msg: str):
        super().__init__(f'Error tra: {msg}')
