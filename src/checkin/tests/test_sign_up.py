from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from application.sign_up import SignUpInput
from application.sign_up import SignUpService
from shared.utils import get_settings
sys.path.append(str(Path(__file__).parent.parent))


class TestSignUpService(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = get_settings()

        self.signup = SignUpService(settings=self.settings)

    def test_api_sign_up(self):
        loaded_embedding = np.load(
            # '/home/hungtech/hdev/AI_Face-login-final/src/model_deployed/tests/embedding.npy',
            # '/home/hungtech/hdev/AI_Face-login-final/output.npy',
            '/home/hungtech/hdev/AI_Face-login-final/hung1.npy',
            # '/home/hungtech/hdev/AI_Face-login-final/hung2.npy'
        )
        print(
            'Image shape:', loaded_embedding.shape,
            'dtype:', loaded_embedding.dtype,
        )

        inputs = SignUpInput(
            image=loaded_embedding,
            user_name='hudsnghm',
            phone='01234567dd89',
            email='hungmanh.aitech@gmail.com',
        )
        result = self.signup.process(inputs=inputs)

        print(result)
