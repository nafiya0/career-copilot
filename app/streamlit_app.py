import streamlit as st

from copilot.pipeline import CareerCopilot
from copilot.schemas import DocKind

st.set_page_config(page_title="Career Copilot", page_icon="💼", layout="wide")


@st.cache_resource
def get_copilot() -> CareerCopilot:
    return CareerCopilot.from_defaults()


copilot = get_copilot()

st.title("Career Copilot")
st.caption("Local-first hybrid RAG (BM25 + ChromaDB + Cross-Encoder) with grounded citations.")

with st.sidebar:
    st.header("Index Documents")
    doc_title = st.text_input("Document Title", placeholder="e.g., Backend Engineer JD")
    doc_kind_label = st.selectbox(
        "Document Type",
        options=[k.value for k in DocKind],
        format_func=lambda v: v.replace("_", " ").title(),
    )
    uploaded_file = st.file_uploader("Upload .txt or .md", type=["txt", "md"])
    pasted_text = st.text_area("Or paste text", height=180, placeholder="Paste resume, JD, or notes...")

    if st.button("Add to Index", type="primary", use_container_width=True):
        raw_text = ""
        title = doc_title.strip()

        if uploaded_file is not None:
            raw_text = uploaded_file.read().decode("utf-8", errors="replace")
            if not title:
                title = uploaded_file.name.rsplit(".", 1)[0]
        elif pasted_text.strip():
            raw_text = pasted_text.strip()

        if not raw_text:
            st.warning("Upload a file or paste some text first.")
        elif not title:
            st.warning("Please enter a Document Title.")
        else:
            with st.spinner("Chunking, extracting skills, and indexing..."):
                doc = copilot.add_text(
                    raw_text,
                    title=title,
                    doc_kind=DocKind(doc_kind_label),
                )
            st.success(f"Indexed **{doc.title}** ({len(doc.chunks)} chunks)")
            if doc.skills:
                st.caption(f"Detected skills: {', '.join(doc.skills)}")

    st.divider()
    st.subheader("Retrieval Settings")
    top_k = st.slider("Final chunks (top_k)", min_value=1, max_value=8, value=4)
    max_per_kind = st.slider("Max chunks per DocKind", min_value=1, max_value=4, value=2)
    filter_kind = st.selectbox(
        "Filter by Document Type (optional)",
        options=["All"] + [k.value for k in DocKind],
    )

st.subheader("Ask Career Copilot")
query = st.text_input(
    "Your question",
    placeholder="e.g., How does my Python and FastAPI experience match the Backend Engineer JD?",
)

if st.button("Ask", type="primary"):
    if not query.strip():
        st.warning("Enter a question first.")
    else:
        selected_kind = None if filter_kind == "All" else DocKind(filter_kind)
        with st.spinner("Retrieving, reranking, and generating grounded answer..."):
            result = copilot.ask(
                query.strip(),
                top_k=top_k,
                max_per_doc_kind=max_per_kind,
                doc_kind=selected_kind,
            )

        st.markdown("### Answer")
        st.write(result.answer.answer)

        if result.answer.cited_chunk_ids:
            st.caption(f"Verified citations: {', '.join(result.answer.cited_chunk_ids)}")
        elif not result.answer.used_fallback:
            st.caption("No verified chunk citations were extracted from the model output.")

        if result.retrieved_hits:
            st.markdown("### Retrieved Evidence")
            for hit in result.retrieved_hits:
                cited_badge = " ✅ Cited" if hit.chunk_id in result.answer.cited_chunk_ids else ""
                header = (
                    f"{hit.title} ({hit.doc_kind.value}) — `{hit.chunk_id}` "
                    f"| score: `{hit.score:.4f}`{cited_badge}"
                )
                with st.expander(header):
                    if hit.skills:
                        st.caption(f"Skills: {', '.join(hit.skills)}")
                    st.write(hit.text)