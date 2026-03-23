from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List, Optional

import faiss
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document
from llama_index.vector_stores.faiss import FaissVectorStore
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import Settings
from app.core.errors import ConfigurationError
from app.retrieval.embeddings import build_embedding_model, infer_embedding_dimension


class VectorStoreManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embed_model = build_embedding_model(settings)
        self.parser = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._index: Optional[VectorStoreIndex] = None

    async def initialize(self) -> None:
        self._index = await asyncio.to_thread(self._load_existing_index)

    async def get_index(self) -> Optional[VectorStoreIndex]:
        if self._index is None:
            self._index = await asyncio.to_thread(self._load_existing_index)
        return self._index

    async def insert_documents(self, documents: List[Document]) -> List[BaseNode]:
        nodes = await asyncio.to_thread(self.parser.get_nodes_from_documents, documents)
        if not nodes:
            return []
        if self._index is None:
            self._index = await asyncio.to_thread(self._create_index_from_nodes, nodes)
        else:
            await asyncio.to_thread(self._index.insert_nodes, nodes)
            await asyncio.to_thread(self._persist_index)
        return nodes

    def backend_name(self) -> str:
        return self.settings.vector_store_backend

    def has_index(self) -> bool:
        return self._index is not None

    def _load_existing_index(self) -> Optional[VectorStoreIndex]:
        if self.settings.vector_store_backend == "pinecone":
            storage_context = self._build_pinecone_storage_context()
            return VectorStoreIndex.from_vector_store(
                vector_store=storage_context.vector_store,
                embed_model=self.embed_model,
            )

        if not self._faiss_persist_ready():
            return None

        vector_store = FaissVectorStore.from_persist_dir(str(self.settings.faiss_index_dir))
        storage_context = StorageContext.from_defaults(
            persist_dir=str(self.settings.faiss_index_dir),
            vector_store=vector_store,
        )
        return load_index_from_storage(storage_context, embed_model=self.embed_model)

    def _create_index_from_nodes(self, nodes: List[BaseNode]) -> VectorStoreIndex:
        storage_context = self._build_storage_context()
        index = VectorStoreIndex(nodes=nodes, storage_context=storage_context, embed_model=self.embed_model)
        self._persist_index(index)
        return index

    def _persist_index(self, index: Optional[VectorStoreIndex] = None) -> None:
        index_to_persist = index or self._index
        if index_to_persist is None:
            return
        if self.settings.vector_store_backend == "faiss":
            index_to_persist.storage_context.persist(persist_dir=str(self.settings.faiss_index_dir))

    def _build_storage_context(self) -> StorageContext:
        if self.settings.vector_store_backend == "pinecone":
            return self._build_pinecone_storage_context()

        self.settings.faiss_index_dir.mkdir(parents=True, exist_ok=True)
        dimension = infer_embedding_dimension(self.settings)
        faiss_index = faiss.IndexFlatL2(dimension)
        vector_store = FaissVectorStore(faiss_index=faiss_index)
        return StorageContext.from_defaults(vector_store=vector_store)

    def _build_pinecone_storage_context(self) -> StorageContext:
        if not self.settings.effective_pinecone_key:
            raise ConfigurationError(
                "PINECONE_API_KEY is required when VECTOR_STORE_BACKEND=pinecone."
            )
        client = Pinecone(api_key=self.settings.effective_pinecone_key)
        existing_indexes_response = client.list_indexes()
        index_items = getattr(existing_indexes_response, "indexes", existing_indexes_response)
        existing_indexes = set()
        for item in index_items:
            if isinstance(item, dict):
                existing_indexes.add(item.get("name"))
            else:
                existing_indexes.add(getattr(item, "name", None))
        if self.settings.pinecone_index_name not in existing_indexes:
            client.create_index(
                name=self.settings.pinecone_index_name,
                dimension=infer_embedding_dimension(self.settings),
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        index = client.Index(self.settings.pinecone_index_name)
        vector_store = PineconeVectorStore(
            pinecone_index=index,
            namespace=self.settings.pinecone_namespace,
        )
        return StorageContext.from_defaults(vector_store=vector_store)

    def _faiss_persist_ready(self) -> bool:
        path = Path(self.settings.faiss_index_dir)
        return path.exists() and any(path.iterdir())
