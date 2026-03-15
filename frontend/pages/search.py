"""의미 검색을 실행하고 결과를 점검하는 페이지."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    # Streamlit 페이지를 직접 실행해도 공용 모듈을 찾을 수 있게 한다.
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from frontend.shared import (
    get_cached_results,
    render_document_details,
    render_sidebar,
    results_to_dataframe,
    setup_page,
    stash_search_results,
)


service = setup_page("Semantic Search")
selected_collection_id, top_k, active_collection, collections = render_sidebar(service)

st.title("Semantic Search")
st.caption("Convert a query into an embedding, search the active collection, and inspect the ranked matches.")

with st.form("semantic-search-form"):
    query = st.text_input(
        "Query",
        value=st.session_state.get("last_query", ""),
        placeholder="Ask a retrieval question or paste a chunk of text to compare...",
    )
    submitted = st.form_submit_button("Run similarity search", type="primary")

if submitted:
    try:
        with st.spinner("Embedding the query and searching the collection..."):
            results = service.search(selected_collection_id, query, top_k=top_k)
        # 검색 결과는 다른 페이지에서도 바로 볼 수 있게 세션에 보관한다.
        stash_search_results(selected_collection_id, query, results)
    except Exception as exc:  # pragma: no cover - depends on model download/runtime environment
        st.error(str(exc))

cached_results = get_cached_results(selected_collection_id)
if cached_results:
    st.markdown("**Search Results**")
    st.dataframe(results_to_dataframe(cached_results), use_container_width=True, hide_index=True)

    document_ids = [row["document_id"] for row in cached_results]
    default_document = st.session_state.get("selected_document_id", document_ids[0])
    if default_document not in document_ids:
        default_document = document_ids[0]

    selected_document_id = st.selectbox(
        "Inspect a search result",
        options=document_ids,
        index=document_ids.index(default_document),
        format_func=lambda doc_id: next(
            (
                f"{row['document_id']} | score={row['score']} | source={row['source']}"
                for row in cached_results
                if row["document_id"] == doc_id
            ),
            doc_id,
        ),
    )
    st.session_state["selected_document_id"] = selected_document_id

    document = service.get_document(selected_collection_id, selected_document_id)
    if document is not None:
        vector = service.get_document_vector(selected_collection_id, selected_document_id)
        score = next(
            (float(row["score"]) for row in cached_results if row["document_id"] == selected_document_id),
            None,
        )
        st.markdown("**Selected Document Chunk**")
        render_document_details(document, vector=vector, search_score=score)
else:
    st.info(
        f"Run a query against '{active_collection.label}' to see similarity scores, metadata, and text previews."
    )
