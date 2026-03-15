"""벡터 통계와 분포를 요약하는 페이지."""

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


service = setup_page("Vector Statistics")
selected_collection_id, top_k, active_collection, collections = render_sidebar(service)

documents = service.list_documents(selected_collection_id)
source_rows = [document.metadata.get("source", "unknown") for document in documents]
source_frame = (
    pd.Series(source_rows, name="source")
    .value_counts()
    .rename_axis("source")
    .reset_index(name="count")
)

# 임베딩 벡터의 노름 분포를 간단한 히스토그램 형태로 보여준다.
distribution = service.get_embedding_distribution(selected_collection_id, bins=8)

st.title("Vector Statistics")
st.caption("Inspect core index metrics and a lightweight view of embedding distribution.")

metrics = st.columns(4)
metrics[0].metric("Backend", active_collection.backend.upper())
metrics[1].metric("Total Vectors", active_collection.total_vectors)
metrics[2].metric("Vector Dimension", active_collection.vector_dimension)
metrics[3].metric("Index Type", active_collection.index_type)

st.markdown("**Collection Details**")
st.json(
    {
        "collection": active_collection.label,
        "collection_id": active_collection.collection_id,
        "storage_path": str(active_collection.index_path),
        "catalog_path": str(active_collection.documents_path),
        "top_k": top_k,
    }
)

if distribution:
    distribution_frame = pd.DataFrame(distribution).set_index("range")
    st.markdown("**Embedding Norm Distribution**")
    st.bar_chart(distribution_frame)
    st.dataframe(distribution_frame.reset_index(), use_container_width=True, hide_index=True)

st.markdown("**Source Breakdown**")
st.bar_chart(source_frame.set_index("source"))
st.dataframe(source_frame, use_container_width=True, hide_index=True)
