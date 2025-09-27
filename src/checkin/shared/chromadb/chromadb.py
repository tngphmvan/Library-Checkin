from __future__ import annotations

import chromadb
from chromadb import Collection
from chromadb.api import ClientAPI
from shared.base import BaseModel
from shared.base import BaseService
from shared.settings import Settings


class ChromaDBInput(BaseModel):
    embedding: list
    id: str


class ChromaDB(BaseService):
    settings: Settings

    @property
    def client(self) -> ClientAPI:
        return chromadb.PersistentClient(path=self.settings.chromadb.path)

    @property
    def collection(self) -> Collection:
        return self.client.get_or_create_collection(name=self.settings.chromadb.name)

    def add(self, inputs: ChromaDBInput):
        """
        Add an embedding to the ChromaDB.

        Parameters:
        inputs (ChromaDBInput): A ChromaDBInput object representing the embedding and ID to be added.
        """
        self.collection.add(
            embeddings=[inputs.embedding],
            metadatas=[{'type': 'embedding', 'description': 'embedded image'}],
            ids=[inputs.id],
        )

    def add_batch(self, inputs: list[ChromaDBInput]):
        """
        Add a batch of embeddings to the ChromaDB.

        Parameters:
        inputs (List[ChromaDBInput]): A list of ChromaDBInput objects representing the embeddings and IDs to be added.
        """
        self.collection.add(
            embeddings=[inp.embedding for inp in inputs],
            metadatas=[
                {'type': 'embedding', 'description': 'embedded image'}
                for _ in inputs
            ],
            ids=[inp.id for inp in inputs],
        )

    def process(self):
        pass
