"""새 백엔드가 따라야 할 공통 인터페이스를 정의한다."""

from __future__ import annotations

from abc import ABC, abstractmethod

from backend.models.document import CollectionStats, Document, SearchResult


class VectorService(ABC):
    """Common contract for vector database adapters."""

    @abstractmethod
    def list_collections(self) -> list[CollectionStats]:
        """Return all available vector collections."""

    @abstractmethod
    def get_collection_stats(self, collection_name: str) -> CollectionStats:
        """Return stats for a single collection."""

    @abstractmethod
    def list_documents(self, collection_name: str) -> list[Document]:
        """Return every document entry for a collection."""

    @abstractmethod
    def get_document(self, collection_name: str, document_id: str) -> Document | None:
        """Return one document by identifier."""

    @abstractmethod
    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """Run a semantic search against the collection."""

    @abstractmethod
    def get_document_vector(self, collection_name: str, document_id: str) -> list[float] | None:
        """Return the stored or reconstructed vector for a document when available."""

    @abstractmethod
    def get_embedding_distribution(
        self, collection_name: str, bins: int = 10
    ) -> list[dict[str, int | str]] | None:
        """Return histogram data for embedding norms when available."""
