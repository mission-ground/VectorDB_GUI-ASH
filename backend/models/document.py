"""문서, 검색 결과, 컬렉션 통계 모델을 정의하는 모듈."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


Metadata = dict[str, Any]


@dataclass(slots=True)
class Document:
    """A document chunk stored alongside vector metadata."""

    document_id: str
    text: str
    metadata: Metadata = field(default_factory=dict)
    score: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Document":
        """Build a document from a JSON-compatible mapping."""

        document_id = str(
            payload.get("document_id")
            or payload.get("id")
            or payload.get("metadata", {}).get("document_id")
            or ""
        )
        if not document_id:
            raise ValueError("Each document entry must include a document_id or id field.")

        # 메타데이터 안에서도 문서 ID를 항상 찾을 수 있게 맞춰 둔다.
        metadata = dict(payload.get("metadata") or {})
        metadata.setdefault("document_id", document_id)

        return cls(
            document_id=document_id,
            text=str(payload.get("text", "")),
            metadata=metadata,
            score=payload.get("score"),
        )

    def preview(self, max_chars: int = 180) -> str:
        """Return a compact preview of the chunk text."""

        normalized = " ".join(self.text.split())
        if len(normalized) <= max_chars:
            return normalized
        return f"{normalized[: max_chars - 3].rstrip()}..."


@dataclass(slots=True)
class SearchResult:
    """A ranked search match returned from a vector similarity query."""

    rank: int
    score: float
    document: Document

    @property
    def document_id(self) -> str:
        """Expose the matched document identifier."""

        return self.document.document_id

    @property
    def metadata(self) -> Metadata:
        """Expose document metadata for table views."""

        return self.document.metadata

    def to_row(self, max_preview_chars: int = 180) -> dict[str, Any]:
        """Serialize the result into a table-friendly mapping."""

        return {
            "rank": self.rank,
            "score": round(self.score, 4),
            "document_id": self.document_id,
            "metadata": self.metadata,
            "text_preview": self.document.preview(max_preview_chars=max_preview_chars),
        }


@dataclass(slots=True)
class CollectionStats:
    """Basic metadata about a vector collection or index."""

    collection_id: str
    name: str
    backend: str
    total_vectors: int
    vector_dimension: int
    index_type: str
    index_path: Path
    documents_path: Path
    notes: str | None = None

    @property
    def label(self) -> str:
        """Return a backend-aware label for UI selection."""

        return f"[{self.backend.upper()}] {self.name}"
