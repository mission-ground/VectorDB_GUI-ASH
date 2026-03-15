"""문서 청크와 메타데이터를 자세히 보는 페이지."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    # Streamlit 페이지를 직접 실행해도 공용 모듈을 찾을 수 있게 한다.
    sys.path.insert(0, str(ROOT_DIR))

from frontend.shared import find_cached_score, render_document_details, render_sidebar, setup_page


service = setup_page("Documents")
selected_collection_id, top_k, active_collection, collections = render_sidebar(service)

documents = service.list_documents(selected_collection_id)
lookup = {document.document_id: document for document in documents}

st.title("Document Viewer")
st.caption("Browse stored chunks, inspect metadata, and preview the underlying embedding values.")

filter_text = st.text_input(
    "Filter documents",
    placeholder="Filter by document id, source, metadata, or text...",
)
normalized_filter = filter_text.strip().lower()
# 문서 ID, 본문, 메타데이터 어디에서든 간단히 필터링할 수 있게 한다.
filtered_documents = [
    document
    for document in documents
    if not normalized_filter
    or normalized_filter in document.document_id.lower()
    or normalized_filter in document.text.lower()
    or normalized_filter in json.dumps(document.metadata).lower()
]

if not filtered_documents:
    st.warning("No documents matched the current filter.")
    st.stop()

st.markdown(f"**Matching Documents ({len(filtered_documents)} / {len(documents)})**")

controls = st.columns(3)
page_size = controls[0].selectbox("Rows per page", options=[10, 25, 50, 100], index=1)
total_pages = max(1, math.ceil(len(filtered_documents) / page_size))
default_page = min(st.session_state.get("documents_page", 1), total_pages)
page_number = controls[1].number_input(
    "Page",
    min_value=1,
    max_value=total_pages,
    value=default_page,
    step=1,
)
st.session_state["documents_page"] = int(page_number)
controls[2].caption(f"Showing page {int(page_number)} of {total_pages}")

start_index = (int(page_number) - 1) * page_size
end_index = start_index + page_size
visible_documents = filtered_documents[start_index:end_index]

preview_rows = [
    {
        "document_id": document.document_id,
        "source": document.metadata.get("source", ""),
        "page": document.metadata.get("page", ""),
        "text_preview": document.preview(120),
    }
    for document in visible_documents
]
st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)

# 선택 박스는 필터 결과 전체를 대상으로 유지해서 특정 문서를 바로 찾을 수 있게 한다.
document_ids = [document.document_id for document in filtered_documents]
default_document = st.session_state.get("selected_document_id", document_ids[0])
if default_document not in document_ids:
    default_document = document_ids[0]

selected_document_id = st.selectbox(
    "Select a document",
    options=document_ids,
    index=document_ids.index(default_document),
    format_func=lambda doc_id: f"{doc_id} | {lookup[doc_id].metadata.get('source', 'unknown source')}",
)
st.session_state["selected_document_id"] = selected_document_id

selected_document = lookup[selected_document_id]
vector = service.get_document_vector(selected_collection_id, selected_document_id)
search_score = find_cached_score(selected_collection_id, selected_document_id)

render_document_details(selected_document, vector=vector, search_score=search_score)
