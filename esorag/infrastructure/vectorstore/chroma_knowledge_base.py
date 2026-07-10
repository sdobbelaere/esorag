"""Adapter: a KnowledgeBase backed by Chroma + a local embedding model.

Chunking (SentenceSplitter), embedding and vector storage all live here,
hidden behind the KnowledgeBase port. The index persists on disk, so it is
built once by ``ingest`` and reopened by ``ask``.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

from esorag.domain.entities import Citation, LoadedDocument, Passage
from esorag.domain.ports.knowledge_base import KnowledgeBase


class ChromaKnowledgeBase(KnowledgeBase):
    """Persistent vector knowledge base over a Chroma collection."""

    def __init__(
        self,
        persist_dir: Path,
        embed_model: BaseEmbedding,
        collection_name: str = "esorag",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        client = chromadb.PersistentClient(path=str(persist_dir))
        collection = client.get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        self._index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=embed_model,
        )
        self._splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def add(self, documents: list[LoadedDocument]) -> int:
        li_docs = [
            Document(text=doc.text, metadata=self._metadata(doc)) for doc in documents
        ]
        nodes = self._splitter.get_nodes_from_documents(li_docs)
        self._index.insert_nodes(nodes)
        return len(nodes)

    def search(self, query: str, k: int = 5) -> list[Passage]:
        retriever = self._index.as_retriever(similarity_top_k=k)
        return [self._to_passage(result) for result in retriever.retrieve(query)]

    @staticmethod
    def _metadata(doc: LoadedDocument) -> dict[str, str]:
        metadata = {"title": doc.title, "source": doc.source}
        if doc.location is not None:
            metadata["location"] = doc.location
        return metadata

    @staticmethod
    def _to_passage(scored_node) -> Passage:
        node = scored_node.node
        metadata = node.metadata or {}
        citation = Citation(
            title=metadata.get("title", "unknown"),
            source=metadata.get("source", "unknown"),
            location=metadata.get("location"),
        )
        return Passage(
            text=node.get_content(),
            citation=citation,
            score=float(scored_node.score or 0.0),
        )
