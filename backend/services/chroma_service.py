"""Chroma 영속 DB를 읽고 검색하는 서비스 모듈."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import chromadb
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    chromadb = None

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    np = None

from backend.models.document import CollectionStats, Document, SearchResult
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_service import VectorService
from utils.config import settings


class ChromaService(VectorService):
    """Chroma PersistentClient 기반 컬렉션 탐색 서비스."""

    backend_name = "chroma"

    def __init__(self, data_dir: Path, embedding_service: EmbeddingService) -> None:
        self.data_dir = Path(data_dir)
        self.embedding_service = embedding_service
        self._clients: dict[Path, Any] = {}

    def list_collections(self) -> list[CollectionStats]:
        """Return every discoverable Chroma collection."""

        databases = self._database_dirs()
        if not databases:
            return []

        self._require_dependencies()
        collections: list[CollectionStats] = []
        for database_dir in databases:
            client = self._get_client(database_dir)
            for collection_name in self._list_collection_names(client):
                collection_key = self._encode_collection_key(database_dir.name, collection_name)
                collections.append(self.get_collection_stats(collection_key))
        return collections

    def get_collection_stats(self, collection_name: str) -> CollectionStats:
        """Return basic stats for a Chroma collection."""

        database_name, actual_collection_name = self._split_collection_key(collection_name)
        database_dir = self._get_database_dir(database_name)
        collection = self._get_collection(database_dir, actual_collection_name)
        total_vectors = int(collection.count())
        first_embedding = self._get_first_embedding(collection)
        vector_dimension = len(first_embedding) if first_embedding is not None else 0
        distance_space = self._get_distance_space(collection)

        notes = (
            "Chroma scores are derived from the collection distance metric for UI display."
            if distance_space != "cosine"
            else None
        )

        return CollectionStats(
            collection_id=f"{self.backend_name}::{database_name}::{actual_collection_name}",
            name=f"{database_name}/{actual_collection_name}",
            backend=self.backend_name,
            total_vectors=total_vectors,
            vector_dimension=vector_dimension,
            index_type=f"Chroma ({distance_space})",
            index_path=database_dir,
            documents_path=database_dir / settings.chroma_catalog_filename,
            notes=notes,
        )

    def list_documents(self, collection_name: str) -> list[Document]:
        """Return all documents stored for a Chroma collection."""

        collection = self._resolve_collection(collection_name)
        total_vectors = int(collection.count())
        if total_vectors == 0:
            return []

        payload = collection.get(
            limit=total_vectors,
            include=["documents", "metadatas"],
        )
        return self._documents_from_payload(payload)

    def get_document(self, collection_name: str, document_id: str) -> Document | None:
        """Look up a single document by identifier."""

        collection = self._resolve_collection(collection_name)
        payload = collection.get(
            ids=[document_id],
            include=["documents", "metadatas"],
        )
        documents = self._documents_from_payload(payload)
        return documents[0] if documents else None

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """Run semantic search against a Chroma collection."""

        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Enter a search query before running semantic search.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        collection = self._resolve_collection(collection_name)
        total_vectors = int(collection.count())
        if total_vectors == 0:
            return []

        query_embedding = self.embedding_service.embed_text(normalized_query)
        payload = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, total_vectors),
            include=["documents", "metadatas", "distances"],
        )

        ids = self._nested_first(payload.get("ids"))
        documents = self._nested_first(payload.get("documents"))
        metadatas = self._nested_first(payload.get("metadatas"))
        distances = self._nested_first(payload.get("distances"))
        distance_space = self._get_distance_space(collection)

        results: list[SearchResult] = []
        for rank, document_id in enumerate(ids, start=1):
            metadata = self._safe_get(metadatas, rank - 1, {})
            document_text = self._safe_get(documents, rank - 1, "")
            distance = float(self._safe_get(distances, rank - 1, 0.0))
            score = self._distance_to_score(distance, distance_space)
            document = Document.from_dict(
                {
                    "document_id": str(document_id),
                    "text": str(document_text),
                    "metadata": dict(metadata or {}),
                    "score": score,
                }
            )
            results.append(SearchResult(rank=rank, score=score, document=document))
        return results

    def get_document_vector(self, collection_name: str, document_id: str) -> list[float] | None:
        """Return the stored embedding for a document when available."""

        collection = self._resolve_collection(collection_name)
        payload = collection.get(
            ids=[document_id],
            include=["embeddings"],
        )
        embeddings = self._as_list(payload.get("embeddings"))
        if len(embeddings) == 0:
            return None
        return [float(value) for value in embeddings[0]]

    def get_embedding_distribution(
        self, collection_name: str, bins: int = 10
    ) -> list[dict[str, int | str]] | None:
        """Return a histogram of embedding norms when vectors are accessible."""

        self._require_dependencies()
        collection = self._resolve_collection(collection_name)
        total_vectors = int(collection.count())
        if total_vectors == 0:
            return None

        payload = collection.get(
            limit=total_vectors,
            include=["embeddings"],
        )
        embeddings = self._as_list(payload.get("embeddings"))
        if len(embeddings) == 0:
            return None

        vectors = np.asarray(embeddings, dtype="float32")
        norms = np.linalg.norm(vectors, axis=1)
        histogram, edges = np.histogram(norms, bins=bins)
        distribution: list[dict[str, int | str]] = []
        for position, count in enumerate(histogram):
            distribution.append(
                {
                    "range": f"{edges[position]:.2f} - {edges[position + 1]:.2f}",
                    "count": int(count),
                }
            )
        return distribution

    def _database_dirs(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        return [
            path
            for path in self.data_dir.iterdir()
            if path.is_dir() and (path / settings.chroma_catalog_filename).exists()
        ]

    def _get_database_dir(self, database_name: str) -> Path:
        database_dir = self.data_dir / database_name
        if not database_dir.exists():
            raise FileNotFoundError(f"Chroma database '{database_name}' was not found in {self.data_dir}.")
        return database_dir

    def _get_client(self, database_dir: Path):
        self._require_dependencies()
        if database_dir not in self._clients:
            self._clients[database_dir] = chromadb.PersistentClient(path=str(database_dir))
        return self._clients[database_dir]

    def _list_collection_names(self, client) -> list[str]:
        collection_entries = client.list_collections()
        names: list[str] = []
        for entry in collection_entries:
            if hasattr(entry, "name"):
                names.append(str(entry.name))
            elif isinstance(entry, str):
                names.append(entry)
            elif isinstance(entry, dict) and entry.get("name"):
                names.append(str(entry["name"]))
        return sorted(names, key=str.lower)

    def _get_collection(self, database_dir: Path, collection_name: str):
        client = self._get_client(database_dir)
        return client.get_collection(name=collection_name)

    def _resolve_collection(self, collection_name: str):
        database_name, actual_collection_name = self._split_collection_key(collection_name)
        database_dir = self._get_database_dir(database_name)
        return self._get_collection(database_dir, actual_collection_name)

    def _get_first_embedding(self, collection) -> list[float] | None:
        if int(collection.count()) == 0:
            return None
        payload = collection.get(limit=1, include=["embeddings"])
        embeddings = self._as_list(payload.get("embeddings"))
        if len(embeddings) == 0:
            return None
        return [float(value) for value in embeddings[0]]

    def _documents_from_payload(self, payload: dict[str, Any]) -> list[Document]:
        ids = self._as_list(payload.get("ids"))
        documents = self._as_list(payload.get("documents"))
        metadatas = self._as_list(payload.get("metadatas"))

        normalized_documents: list[Document] = []
        for index, document_id in enumerate(ids):
            normalized_documents.append(
                Document.from_dict(
                    {
                        "document_id": str(document_id),
                        "text": str(self._safe_get(documents, index, "")),
                        "metadata": dict(self._safe_get(metadatas, index, {}) or {}),
                    }
                )
            )
        return normalized_documents

    def _encode_collection_key(self, database_name: str, collection_name: str) -> str:
        return f"{database_name}::{collection_name}"

    def _split_collection_key(self, collection_name: str) -> tuple[str, str]:
        if "::" not in collection_name:
            raise ValueError(
                "Chroma collection identifiers must be provided as '<database>::<collection>'."
            )
        return tuple(collection_name.split("::", 1))

    def _get_distance_space(self, collection) -> str:
        metadata = getattr(collection, "metadata", None) or {}
        return str(metadata.get("hnsw:space", "cosine")).lower()

    def _distance_to_score(self, distance: float, distance_space: str) -> float:
        if distance_space == "cosine":
            return float(1.0 - distance)
        if distance_space == "l2":
            return float(1.0 / (1.0 + distance))
        return float(distance)

    def _nested_first(self, value: Any) -> list[Any]:
        normalized = self._as_list(value)
        if len(normalized) == 0:
            return []
        first = normalized[0]
        if isinstance(first, list):
            return first
        if np is not None and isinstance(first, np.ndarray):
            return first.tolist()
        return normalized

    def _as_list(self, value: Any) -> list[Any]:
        if value is None:
            return []
        if np is not None and isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        return list(value)

    def _safe_get(self, items: list[Any], index: int, default: Any) -> Any:
        if index < len(items):
            return items[index]
        return default

    def _require_dependencies(self) -> None:
        if chromadb is None or np is None:
            raise RuntimeError(
                "Missing Chroma dependencies. Install requirements.txt before running the app."
            )
