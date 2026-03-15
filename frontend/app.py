"""메인 대시보드 페이지."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    # Streamlit 단일 실행에서도 프로젝트 루트를 import 경로에 넣는다.
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from frontend.shared import get_cached_results, render_sidebar, setup_page


service = setup_page("Vector Database Explorer")
selected_collection_id, top_k, active_collection, collections = render_sidebar(service)

st.title("Vector Database Explorer")
st.caption(
    "A Streamlit-based developer tool for inspecting FAISS and Chroma collections, "
    "testing semantic search, and debugging retrieval behavior in RAG pipelines."
)

# 첫 화면에서는 현재 선택된 컬렉션의 핵심 상태를 빠르게 요약해 준다.
metrics = st.columns(4)
metrics[0].metric("Backend", active_collection.backend.upper())
metrics[1].metric("Vectors", active_collection.total_vectors)
metrics[2].metric("Dimension", active_collection.vector_dimension)
metrics[3].metric("Index Type", active_collection.index_type)

st.subheader("MVP Workflow")
st.write(
    "Use the left navigation to open Collection Browser, Semantic Search, Documents, and Stats. "
    "FAISS folders and Chroma persistent databases are both discovered automatically from the data directory."
)

summary_rows = [
    {
        "backend": collection.backend,
        "collection": collection.name,
        "total_vectors": collection.total_vectors,
        "vector_dimension": collection.vector_dimension,
        "index_type": collection.index_type,
    }
    for collection in collections
]
st.markdown("**Available Collections**")
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

cached_results = get_cached_results(selected_collection_id)
if cached_results:
    st.markdown("**Latest Search Snapshot**")
    st.dataframe(pd.DataFrame(cached_results), use_container_width=True, hide_index=True)
else:
    st.info(
        f"Run a query against '{active_collection.label}' to inspect similarity scores, metadata, and text previews."
    )

st.markdown("**Run Command**")
st.code("streamlit run frontend/app.py", language="bash")
