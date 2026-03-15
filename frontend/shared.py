"""여러 Streamlit 페이지가 함께 쓰는 공통 헬퍼 모듈."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from backend.models.document import CollectionStats, Document, SearchResult
from backend.services.chroma_service import ChromaService
from backend.services.embedding_service import EmbeddingService
from backend.services.explorer_service import ExplorerService
from backend.services.faiss_service import FaissService
from utils.config import settings


@st.cache_resource(show_spinner=False)
def get_vector_service() -> ExplorerService:
    """Create a cached multi-backend service for the current Streamlit session."""

    # 페이지를 이동해도 같은 서비스 인스턴스를 재사용한다.
    embedding_service = EmbeddingService(settings.embedding_model_name)
    services = {
        "faiss": FaissService(data_dir=settings.data_dir, embedding_service=embedding_service),
        "chroma": ChromaService(data_dir=settings.data_dir, embedding_service=embedding_service),
    }
    return ExplorerService(services=services)


def setup_page(page_title: str) -> ExplorerService:
    """Apply shared page configuration and return the cached service."""

    st.set_page_config(
        page_title=f"{page_title} | {settings.app_name}",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    return get_vector_service()


def render_sidebar(
    service: ExplorerService,
) -> tuple[str, int, CollectionStats, list[CollectionStats]]:
    """Render the shared sidebar with collection and search controls."""

    with st.sidebar:
        st.header(settings.app_name)
        st.caption("Inspect FAISS and Chroma collections, then debug retrieval results in one place.")

        try:
            collections = service.list_collections()
        except Exception as exc:  # pragma: no cover - depends on environment and installed deps
            st.error(str(exc))
            st.caption("Install the dependencies from requirements.txt, then rerun the app.")
            st.stop()

        if service.last_collection_errors:
            for message in service.last_collection_errors:
                st.warning(f"Skipped backend: {message}")

        if not collections:
            st.warning("No FAISS or Chroma collections were found in the data directory.")
            st.stop()

        collection_lookup = {collection.collection_id: collection for collection in collections}
        collection_ids = list(collection_lookup)
        default_collection_id = st.session_state.get(
            "selected_collection_id",
            settings.sample_collection_id,
        )
        if default_collection_id not in collection_lookup:
            default_collection_id = collection_ids[0]

        selected_collection_id = st.selectbox(
            "Collection selection",
            options=collection_ids,
            index=collection_ids.index(default_collection_id),
            format_func=lambda collection_id: collection_lookup[collection_id].label,
        )
        st.session_state["selected_collection_id"] = selected_collection_id

        active_collection = collection_lookup[selected_collection_id]
        max_top_k = max(1, min(20, active_collection.total_vectors or 20))
        default_top_k = min(st.session_state.get("top_k", settings.default_top_k), max_top_k)
        top_k = st.slider("Top K", min_value=1, max_value=max_top_k, value=default_top_k)
        st.session_state["top_k"] = top_k

        st.markdown("**Active collection**")
        st.caption(
            f"{active_collection.label} | {active_collection.total_vectors} vectors | "
            f"dim {active_collection.vector_dimension} | {active_collection.index_type}"
        )
        st.markdown("**Search parameters**")
        st.caption(f"Embedding model: `{settings.embedding_model_name}`")

    return selected_collection_id, top_k, active_collection, collections


def stash_search_results(
    collection_id: str,
    query: str,
    results: list[SearchResult],
) -> None:
    """Persist search results in session state so other pages can inspect them."""

    # 검색 페이지와 문서 페이지가 같은 결과를 공유하도록 세션에 저장한다.
    st.session_state["last_query"] = query
    st.session_state["last_results_collection_id"] = collection_id
    st.session_state["last_results"] = [
        {
            "rank": result.rank,
            "score": round(result.score, 4),
            "document_id": result.document_id,
            "source": result.metadata.get("source", ""),
            "page": result.metadata.get("page", ""),
            "metadata": json.dumps(result.metadata, ensure_ascii=False),
            "text_preview": result.document.preview(settings.max_preview_chars),
        }
        for result in results
    ]
    if results:
        st.session_state["selected_document_id"] = results[0].document_id


def get_cached_results(collection_id: str) -> list[dict[str, Any]]:
    """Return cached search results for the active collection."""

    if st.session_state.get("last_results_collection_id") != collection_id:
        return []
    return list(st.session_state.get("last_results", []))


def results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert session-stored search results into a dataframe."""

    if not results:
        return pd.DataFrame(
            columns=["rank", "score", "document_id", "source", "page", "metadata", "text_preview"]
        )
    return pd.DataFrame(results)


def find_cached_score(collection_id: str, document_id: str) -> float | None:
    """Look up the latest cached score for a selected document."""

    for row in get_cached_results(collection_id):
        if row.get("document_id") == document_id:
            score = row.get("score")
            return float(score) if score is not None else None
    return None


def render_document_details(
    document: Document,
    vector: list[float] | None = None,
    search_score: float | None = None,
) -> None:
    """Render the document chunk, metadata, and optional vector preview."""

    metrics = st.columns(4)
    metrics[0].metric("Document ID", document.document_id)
    metrics[1].metric("Source", str(document.metadata.get("source", "-")))
    metrics[2].metric("Page", str(document.metadata.get("page", "-")))
    if search_score is not None:
        metrics[3].metric("Last Search Score", f"{search_score:.4f}")
    else:
        metrics[3].metric("Metadata Fields", str(len(document.metadata)))

    st.markdown("**Metadata**")
    st.json(document.metadata)

    if vector is not None:
        preview_size = min(12, len(vector))
        preview_frame = pd.DataFrame(
            {
                "dimension": list(range(preview_size)),
                "value": [round(value, 4) for value in vector[:preview_size]],
            }
        )
        st.markdown("**Vector Preview**")
        st.dataframe(preview_frame, use_container_width=True, hide_index=True)
        st.caption(f"Showing the first {preview_size} of {len(vector)} vector dimensions.")

    st.markdown("**Full Chunk**")
    st.write(document.text)
