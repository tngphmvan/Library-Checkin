from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from chromadb.api.types import IncludeEnum
from shared.chromadb import ChromaDB
from shared.utils import get_settings
sys.path.append(str(Path(__file__).parent.parent))  # type: ignore


class TestChromaDB(unittest.TestCase):
    def setUp(self):
        self.settings = get_settings()
        self.chromadb = ChromaDB(settings=self.settings)

    def test_add_single_embedding(self):
        # embedding = np.random.rand(512).tolist()
        # print(embedding)
        # input_data = ChromaDBInput(embedding=embedding, id="image_004")
        # self.chromadb.add(input_data)
        # Tạo embedding ngẫu nhiên
        embedding = np.random.rand(512)  # Vector 512 chiều
        document = 'Example document'
        metadata = {'author': 'User'}
        doc_id = 'doc_001'

        # Lưu embedding
        self.chromadb.collection.add(
            embeddings=[embedding.tolist()],  # Chuyển numpy array thành list
            documents=[document],
            metadatas=[metadata],
            ids=[doc_id],
        )

    def test_clear_collection(self):
        self.chromadb.collection.delete(ids=['image_003'])

    def test_get_collection(self):
        results = self.chromadb.collection.get(
            include=[IncludeEnum.embeddings],
        )
        print(results)


if __name__ == '__main__':
    unittest.main()
