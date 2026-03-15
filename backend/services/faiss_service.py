"""FAISS 기반 벡터 검색 기능을 제공하는 서비스 모듈."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    faiss = None

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - dependency is installed by requirements.txt
    np = None

from backend.models.document import CollectionStats, Document, SearchResult
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_service import VectorService
from utils.config import settings


class FaissService(VectorService):
    """FAISS adapter used by the Streamlit explorer MVP."""

    backend_name = "faiss"

    def __init__(self, data_dir: Path, embedding_service: EmbeddingService) -> None:
        self.data_dir = Path(data_dir)
        self.embedding_service = embedding_service

    def list_collections(self) -> list[CollectionStats]:
        """Return every discoverable FAISS-backed collection."""

        collections: list[CollectionStats] = []
        for collection_dir in sorted(self._collection_dirs(), key=lambda item: item.name.lower()):
            collections.append(self.get_collection_stats(collection_dir.name))
        return collections

    def get_collection_stats(self, collection_name: str) -> CollectionStats:
        """Return basic index stats for a FAISS collection."""

        collection_dir = self._get_collection_dir(collection_name)
        documents_path = collection_dir / settings.documents_filename
        index = self._load_index(collection_name)

        notes = None
        document_count = len(self._load_documents(collection_name))
        if document_count != index.ntotal:
            notes = (
                "The document count does not match the FAISS index size. "
                "Rebuild the index if retrieval looks inconsistent."
            )

        return CollectionStats(
            collection_id=f"{self.backend_name}::{collection_name}",
            name=collection_name,
            backend=self.backend_name,
            total_vectors=int(index.ntotal),
            vector_dimension=int(index.d),
            index_type=type(index).__name__,
            index_path=collection_dir / settings.index_filename,
            documents_path=documents_path,
            notes=notes,
        )

    def list_documents(self, collection_name: str) -> list[Document]:
        """Return all documents stored for a collection."""

        return self._load_documents(collection_name)

    def get_document(self, collection_name: str, document_id: str) -> Document | None:
        """Look up a document by identifier."""

        for document in self._load_documents(collection_name):
            if document.document_id == document_id:
                return document
        return None

    def search(self, collection_name: str, query: str, top_k: int = 5) -> list[SearchResult]:
        """Run cosine-similarity search via normalized embeddings and IndexFlatIP."""

        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("Enter a search query before running semantic search.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        documents = self._load_documents(collection_name)
        if not documents:
            return []

        index = self._load_index(collection_name)
        query_vector = self.embedding_service.embed_text(normalized_query)
        query_vector = np.asarray(query_vector, dtype="float32").reshape(1, -1)

        distances, indices = index.search(query_vector, min(top_k, len(documents)))
        results: list[SearchResult] = []

        # FAISS 결과 인덱스를 메타데이터 목록과 다시 연결한다.
        for rank, (score, document_index) in enumerate(
            zip(distances[0], indices[0]),
            start=1,
        ):
            if document_index < 0 or document_index >= len(documents):
                continue

            document = documents[int(document_index)]
            results.append(
                SearchResult(
                    rank=rank,
                    score=float(score),
                    document=document,
                )
            )

        return results

    def get_embedding_distribution(
        self, collection_name: str, bins: int = 10
    ) -> list[dict[str, int | str]] | None:
        """Return a histogram of embedding norms when vectors are accessible."""

        self._require_dependencies()
        embeddings_path = self._get_collection_dir(collection_name) / settings.embeddings_filename

        embeddings = None
        if embeddings_path.exists():
            embeddings = np.load(str(embeddings_path))
        else:
            index = self._load_index(collection_name)
            if hasattr(index, "reconstruct_n") and index.ntotal > 0:
                embeddings = index.reconstruct_n(0, index.ntotal)

        if embeddings is None or len(embeddings) == 0:
            return None

        norms = np.linalg.norm(embeddings, axis=1)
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

    def get_document_vector(self, collection_name: str, document_id: str) -> list[float] | None:
        """Return a reconstructed vector for document inspection when available."""

        self._require_dependencies()
        documents = self._load_documents(collection_name)
        for index_position, document in enumerate(documents):
            if document.document_id != document_id:
                continue

            embeddings_path = self._get_collection_dir(collection_name) / settings.embeddings_filename
            if embeddings_path.exists():
                embeddings = np.load(str(embeddings_path))
                return embeddings[index_position].astype(float).tolist()

            index = self._load_index(collection_name)
            if hasattr(index, "reconstruct"):
                return np.asarray(index.reconstruct(index_position), dtype="float32").tolist()
            return None
        return None

    def _collection_dirs(self) -> list[Path]:
        if not self.data_dir.exists():
            return []
        return [
            path
            for path in self.data_dir.iterdir()
            if path.is_dir() and (path / settings.documents_filename).exists()
        ]

    def _get_collection_dir(self, collection_name: str) -> Path:
        collection_dir = self.data_dir / collection_name
        if not collection_dir.exists():
            raise FileNotFoundError(f"Collection '{collection_name}' was not found in {self.data_dir}.")
        return collection_dir

    def _load_documents(self, collection_name: str) -> list[Document]:
        documents_path = self._get_collection_dir(collection_name) / settings.documents_filename
        if not documents_path.exists():
            raise FileNotFoundError(
                f"Metadata file '{settings.documents_filename}' is missing for collection '{collection_name}'."
            )

        # Windows 환경에서 저장된 UTF-8 BOM JSON도 함께 읽을 수 있게 처리한다.
        payload = json.loads(documents_path.read_text(encoding="utf-8-sig"))
        document_entries = payload.get("documents", payload) if isinstance(payload, dict) else payload
        if not isinstance(document_entries, list):
            raise ValueError(
                f"Metadata file '{documents_path}' must contain a list or a 'documents' list."
            )

        return [Document.from_dict(entry) for entry in document_entries]

    def _load_index(self, collection_name: str):
        self._require_dependencies()
        collection_dir = self._get_collection_dir(collection_name)
        index_path = collection_dir / settings.index_filename

        if not index_path.exists():
            # 샘플 데이터처럼 인덱스가 없으면 첫 접근 시 자동 생성한다.
            self._build_index(collection_name)

        return faiss.read_index(str(index_path))

    def _build_index(self, collection_name: str) -> None:
        documents = self._load_documents(collection_name)
        if not documents:
            raise ValueError(f"Collection '{collection_name}' does not contain any documents.")

        embeddings = self.embedding_service.embed_texts([document.text for document in documents])
        embeddings = np.asarray(embeddings, dtype="float32")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(documents):
            raise ValueError("Embedding generation returned an unexpected shape.")

        index = faiss.IndexFlatIP(int(embeddings.shape[1]))
        index.add(np.ascontiguousarray(embeddings))

        collection_dir = self._get_collection_dir(collection_name)
        faiss.write_index(index, str(collection_dir / settings.index_filename))
        np.save(str(collection_dir / settings.embeddings_filename), embeddings)

    def _require_dependencies(self) -> None:
        if faiss is None or np is None:
            raise RuntimeError(
                "Missing FAISS dependencies. Install requirements.txt before running the app."
            )
