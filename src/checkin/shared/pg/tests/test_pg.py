from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from uuid import uuid4

from dotenv import find_dotenv
from dotenv import load_dotenv
from shared.pg import SQLDatabase as Database
from shared.pg import User
sys.path.append(str(Path(__file__).parent.parent.parent.parent))
print(str(Path(__file__).parent.parent.parent.parent))

load_dotenv(find_dotenv())


class TestSQLDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self.database = Database(
            host='localhost:15432',
            db=os.environ.get('POSTGRES__DB', 'test'),
            username=os.environ.get('POSTGRES__USERNAME', 'test'),
            password=os.environ.get('POSTGRES__PASSWORD', 'test'),
        )

    def test_user_crud(self):
        data = {
            'id': uuid4().hex,
            'user_name': 'test',
            'email': 'test@gmail.com',
            'phone': '1234567899',
        }

        new_data = {
            'user_name': 'test1',
            'email': 'test1@gmail.com',
            'phone': '1234567890',
        }

        datamodel = User(**data)  # type: ignore
        with self.database.sessionmaker() as session:
            obj = self.database.insert_user(session, datamodel)
            self.assertIsNotNone(obj.id)
            self.assertIsNotNone(obj.createdAt)

        with self.database.sessionmaker() as session:
            if not obj.id:
                self.skipTest('User not found')

            queried_obj = self.database.get_user_by_id(session, obj.id)
            self.assertIsNotNone(queried_obj)
            for k, v in obj.model_dump().items():
                self.assertEqual(getattr(queried_obj, k), v)

        with self.database.sessionmaker() as session:
            updated_obj = self.database.update_user(
                session,
                User(**new_data, id=obj.id),  # type: ignore
            )
            self.assertIsNotNone(updated_obj)
            if not updated_obj:
                self.fail('User not found')
            self.assertNotEqual(updated_obj.updatedAt, obj.updatedAt)
            for k, v in new_data.items():
                self.assertEqual(getattr(updated_obj, k), v)

        # with self.database.sessionmaker() as session:
        #     deleted_obj = self.database.delete_user(session, obj.id)
        #     self.assertIsNotNone(deleted_obj)
        #     if not deleted_obj:
        #         self.fail('User not found')
        #     self.assertEqual(deleted_obj.id, obj.id)
        #     self.assertIsNotNone(deleted_obj.updatedAt)
        #     if not deleted_obj.id:
        #         self.fail('User not found')
        #     self.assertIsNone(self.database.get_user_by_id(session, deleted_obj.id))
