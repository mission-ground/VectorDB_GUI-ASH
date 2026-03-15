"""여러 벡터 백엔드를 하나의 서비스처럼 묶는 집계 모듈."""

from __future__ import annotations

from backend.models.document import CollectionStats, Document, SearchResult
from backend.services.vector_service import VectorService


class ExplorerService(VectorService):
    """Dispatch collection operations to the appropriate backend adapter."""

    def __init__(self, services: dict[str, VectorService]) -> None:
        self.services = services
        self.last_collection_errors: list[str] = []

    def list_collections(self) -> list[CollectionStats]:
        """Return collections from every registered backend."""

        collections: list[CollectionStats] = []
        errors: list[str] = []
        for backend_name, service in self.services.items():
            try:
                backend_collections = service.list_collections()
                collections.extend(backend_collections)
            except Exception as exc:
                errors.append(f"{backend_name.upper()}: {exc}")
        self.last_collection_errors = errors
        return sorted(collections, key=lambda item: (item.backend.lower(), item.name.lower()))

    def get_collection_stats(self, collection_name: str) -> CollectionStats:
        """Return stats for a single collection."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.get_collection_stats(native_collection_name)

    def list_documents(self, collection_name: str) -> list[Document]:
        """Return every document entry for a collection."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.list_documents(native_collection_name)

    def get_document(self, collection_name: str, document_id: str) -> Document | None:
        """Return one document by identifier."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.get_document(native_collection_name, document_id)

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """Run a semantic search against the collection."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.search(native_collection_name, query, top_k=top_k)

    def get_document_vector(self, collection_name: str, document_id: str) -> list[float] | None:
        """Return the stored or reconstructed vector for a document when available."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.get_document_vector(native_collection_name, document_id)

    def get_embedding_distribution(
        self, collection_name: str, bins: int = 10
    ) -> list[dict[str, int | str]] | None:
        """Return histogram data for embedding norms when available."""

        service, native_collection_name = self._resolve_service(collection_name)
        return service.get_embedding_distribution(native_collection_name, bins=bins)

    def _resolve_service(self, collection_name: str) -> tuple[VectorService, str]:
        if "::" in collection_name:
            backend_name, native_collection_name = collection_name.split("::", 1)
            service = self.services.get(backend_name)
            if service is None:
                raise ValueError(f"Unsupported backend '{backend_name}'.")
            return service, native_collection_name

        # 기존 FAISS 전용 식별자와도 호환되도록 기본 백엔드는 FAISS로 둔다.
        default_service = self.services.get("faiss")
        if default_service is None:
            raise ValueError("No default FAISS backend is registered.")
        return default_service, collection_name
