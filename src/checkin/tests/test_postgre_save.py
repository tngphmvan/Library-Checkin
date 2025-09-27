from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from dotenv import load_dotenv
from shared.pg import SQLDatabase as Database
from shared.pg import User
sys.path.append(str(Path(__file__).parent.parent))

load_dotenv()


class Postgre(unittest.TestCase):
    def setUp(self) -> None:

        self.database = Database(
            host=os.getenv('POSTGRES__HOST'),
            db=os.getenv('POSTGRES__DB'),
            username=os.getenv('POSTGRES__USERNAME'),
            password=os.getenv('POSTGRES__PASSWORD'),
        )

    def test_add_single_embedding(self):

        datamodel = User(
            id='12345',
            user_name='Dat Nguyen',
            email='dat@example.com',
            phone='0123456789',
        )
        with self.database.get_session() as session:
            obj = self.database.insert_user(session, datamodel)
            self.assertIsNotNone(obj.id)
            self.assertIsNotNone(obj.createdAt)


if __name__ == '__main__':
    unittest.main()
