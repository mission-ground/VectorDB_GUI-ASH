"""컬렉션 정보를 요약해서 보여주는 페이지."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    # Streamlit 페이지를 직접 실행해도 공용 모듈을 찾을 수 있게 한다.
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from frontend.shared import render_sidebar, setup_page


service = setup_page("Collection Browser")
selected_collection_id, top_k, active_collection, collections = render_sidebar(service)

st.title("Collection Browser")
st.caption("Browse FAISS and Chroma collections, then inspect their storage footprint.")

collection_rows = [
    {
        "backend": collection.backend,
        "collection": collection.name,
        "total_vectors": collection.total_vectors,
        "vector_dimension": collection.vector_dimension,
        "index_type": collection.index_type,
        "storage_path": str(collection.index_path),
    }
    for collection in collections
]
st.dataframe(pd.DataFrame(collection_rows), use_container_width=True, hide_index=True)

if active_collection.notes:
    st.warning(active_collection.notes)

stats = st.columns(4)
st.markdown(f"**Selected Collection: `{active_collection.label}`**")
stats[0].metric("Backend", active_collection.backend.upper())
stats[1].metric("Vectors", active_collection.total_vectors)
stats[2].metric("Dimension", active_collection.vector_dimension)
stats[3].metric("Top K Default", top_k)

st.markdown("**Storage Paths**")
st.json(
    {
        "storage_path": str(active_collection.index_path),
        "catalog_path": str(active_collection.documents_path),
        "collection_id": active_collection.collection_id,
    }
)

# 메타데이터가 잘 연결됐는지 빠르게 보기 위해 문서 일부를 함께 보여준다.
documents = service.list_documents(selected_collection_id)
preview_rows = [
    {
        "document_id": document.document_id,
        "source": document.metadata.get("source", ""),
        "page": document.metadata.get("page", ""),
        "text_preview": document.preview(120),
    }
    for document in documents[: min(20, len(documents))]
]

st.markdown("**Document Preview**")
st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)
