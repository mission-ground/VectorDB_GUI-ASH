"""앱 전역 설정과 기본 경로를 모아두는 모듈."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT_DIR / "data"


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Static configuration for the local Streamlit application."""

    app_name: str = "Vector Database Explorer"
    embedding_model_name: str = os.getenv(
        "VECTOR_EXPLORER_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    default_top_k: int = int(os.getenv("VECTOR_EXPLORER_TOP_K", "5"))
    max_preview_chars: int = 180
    sample_collection_id: str = "faiss::sample_index"
    root_dir: Path = ROOT_DIR
    data_dir: Path = Path(os.getenv("VECTOR_EXPLORER_DATA_DIR", str(DEFAULT_DATA_DIR)))
    index_filename: str = "index.faiss"
    documents_filename: str = "documents.json"
    embeddings_filename: str = "embeddings.npy"
    chroma_catalog_filename: str = "chroma.sqlite3"


# 여러 페이지에서 같은 설정 객체를 재사용한다.
settings = AppConfig()
