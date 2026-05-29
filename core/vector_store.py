"""ChromaDB vector store for document chunks and embeddings."""

import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings


class VectorStore:
    """Local ChromaDB-backed vector store for RAG retrieval."""

    def __init__(self, persist_dir: str = "./rag_data"):
        self.persist_dir = persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    def get_or_create_collection(self, name: str = "documents"):
        """Get an existing collection or create a new one."""
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        collection_name: str,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> int:
        """Add embedded chunks to the collection. Returns number of items added."""
        if not chunks:
            return 0

        collection = self.get_or_create_collection(collection_name)

        ids = [str(uuid.uuid4()) for _ in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [
            {"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks
        ]

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        """Retrieve the top-n most relevant chunks for a query."""
        collection = self.get_or_create_collection(collection_name)

        if collection.count() == 0:
            return []

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict] = []
        if not results["ids"] or not results["ids"][0]:
            return hits

        for i, doc_id in enumerate(results["ids"][0]):
            hits.append({
                "id": doc_id,
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i].get("source", "unknown"),
                "chunk_index": results["metadatas"][0][i].get("chunk_index", 0),
                "distance": results["distances"][0][i] if results["distances"] else 0.0,
            })

        return hits

    def get_document_count(self, collection_name: str = "documents") -> int:
        collection = self.get_or_create_collection(collection_name)
        return collection.count()

    def get_unique_sources(self, collection_name: str = "documents") -> list[str]:
        collection = self.get_or_create_collection(collection_name)
        if collection.count() == 0:
            return []
        result = collection.get(include=["metadatas"])
        sources: set[str] = set()
        if result["metadatas"]:
            for m in result["metadatas"]:
                sources.add(m.get("source", "unknown"))
        return sorted(sources)

    def delete_collection(self, name: str = "documents") -> None:
        try:
            self._client.delete_collection(name)
        except ValueError:
            pass
