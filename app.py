import collections
import collections.abc
if not hasattr(collections, "MutableSet"):
    collections.MutableSet = collections.abc.MutableSet
if not hasattr(collections, "Mapping"):
    collections.Mapping = collections.abc.Mapping
if not hasattr(collections, "MutableMapping"):
    collections.MutableMapping = collections.abc.MutableMapping

import os
import hashlib
import streamlit as st
from backend.src.config import settings
from backend.src.llm.llm_service import OllamaLLMService
from backend.src.rag.hybrid_retriever import HybridRetriever
from backend.src.rag.chunker import DocumentChunker
from backend.src.rag.document_loader import DocumentLoader
from backend.src.rag.text_cleaner import TextCleaner
from backend.src.rag.semantic_chunker import SemanticChunker
from backend.src.rag.reranker import Reranker
from backend.src.rag.guardrails import AIGuardrails

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Health Insurance Prior Auth AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Premium Dark Theme & Clean UI Styling ────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        background: linear-gradient(160deg, #090d16 0%, #111827 50%, #0d1322 100%);
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }

    /* ── Main App Header ── */
    .app-header {
        background: linear-gradient(135deg, rgba(30, 58, 138, 0.4) 0%, rgba(15, 23, 42, 0.85) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(96, 165, 250, 0.2);
        border-radius: 16px;
        padding: 1.25rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.4);
    }
    .app-header h1 {
        margin: 0; font-size: 1.6rem; font-weight: 700;
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
    }
    .app-header p {
        margin: 0.35rem 0 0 0; font-size: 0.88rem; color: #94a3b8; font-weight: 400;
    }

    /* ── High Contrast Chat Input Field ── */
    .stChatInput {
        padding-bottom: 0.5rem;
    }
    .stChatInput > div {
        background: #1e293b !important;
        border: 1px solid #475569 !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25) !important;
    }
    .stChatInput textarea,
    .stChatInput input {
        color: #ffffff !important;
        background: #1e293b !important;
        caret-color: #38bdf8 !important;
        font-size: 0.95rem !important;
        font-weight: 500 !important;
    }
    .stChatInput textarea::placeholder,
    .stChatInput input::placeholder {
        color: #94a3b8 !important;
    }

    /* ── Chat Message Containers ── */
    .stChatMessage {
        background: rgba(30, 41, 59, 0.6) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(51, 65, 85, 0.5) !important;
        border-radius: 14px !important;
        margin-bottom: 0.6rem;
        padding: 0.75rem 1rem !important;
    }
    .stChatMessage [data-testid="stMarkdownContainer"] p {
        color: #f8fafc !important;
        font-size: 0.94rem;
        line-height: 1.55;
    }
    div[data-testid="stChatMessageContent"] {
        color: #f1f5f9 !important;
    }

    /* ── Sidebar Redesign ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #151e32 100%) !important;
        border-right: 1px solid rgba(51, 65, 85, 0.6);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #60a5fa; font-size: 0.95rem; font-weight: 600; margin-bottom: 0.4rem;
    }

    /* ── Custom Status Badges ── */
    .status-badge {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 5px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 600;
    }
    .badge-online {
        background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.4); color: #34d399;
    }
    .badge-offline {
        background: rgba(245, 158, 11, 0.15); border: 1px solid rgba(245, 158, 11, 0.4); color: #fbbf24;
    }

    /* ── Knowledge Base Panel ── */
    .kb-stats {
        background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(51, 65, 85, 0.6);
        border-radius: 12px; padding: 0.85rem; margin-top: 0.5rem;
    }
    .kb-stats .stat-row {
        display: flex; justify-content: space-between; padding: 4px 0; font-size: 0.83rem;
    }
    .kb-stats .stat-label { color: #94a3b8; }
    .kb-stats .stat-value { color: #f1f5f9; font-weight: 600; }

    /* ── Source Citation Cards ── */
    .source-card {
        background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(51, 65, 85, 0.6);
        border-radius: 8px; padding: 0.65rem 0.85rem; margin-top: 0.4rem; font-size: 0.82rem;
    }
    .source-card .src-title { color: #38bdf8; font-weight: 600; font-size: 0.83rem; }
    .source-card .src-section { color: #94a3b8; font-size: 0.78rem; }
    .source-card .src-snippet {
        color: #cbd5e1; font-size: 0.79rem; margin-top: 5px;
        border-left: 3px solid #0284c7; padding-left: 10px; font-style: italic;
    }

    /* ── Sidebar File List Items ── */
    .file-item {
        background: rgba(30, 41, 59, 0.6); border: 1px solid rgba(51, 65, 85, 0.5);
        border-radius: 8px; padding: 0.45rem 0.75rem; margin-bottom: 0.35rem;
        font-size: 0.81rem; display: flex; justify-content: space-between; align-items: center;
    }
    .file-item .fname { color: #f1f5f9; font-weight: 500; }
    .file-item .fmeta { color: #64748b; font-size: 0.74rem; }
</style>
""", unsafe_allow_html=True)


# ── Fast Cached ML Models ───────────────────────────────────────────────────

@st.cache_resource
def load_encoder():
    """Load SentenceTransformer model once."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None

@st.cache_resource
def load_reranker():
    """Load CrossEncoder reranker once."""
    return Reranker()

@st.cache_resource
def load_base_data():
    """Load base JSON policies/guidelines/records once."""
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "backend", "data"))
    chunker = DocumentChunker(data_dir)
    return chunker.load_and_chunk_all()


ENCODER = load_encoder()
RERANKER = load_reranker()
BASE_CHUNKS = load_base_data()
OLLAMA = OllamaLLMService()


def build_retriever(chunks):
    """Build HybridRetriever with pre-cached encoder and reranker."""
    return HybridRetriever(chunks, encoder=ENCODER, reranker=RERANKER)


def compute_file_hash(file_bytes: bytes) -> str:
    """Compute SHA-256 hash for exact duplicate detection."""
    return hashlib.sha256(file_bytes).hexdigest()


def process_single_file(fname: str, file_bytes: bytes):
    """Parse, clean, and semantically chunk an uploaded document."""
    semantic_chunker = SemanticChunker(max_chunk_sentences=3)
    pages_data = DocumentLoader.load_document(file_bytes, fname)
    total_pages = len(pages_data)

    all_text = "\n\n".join([p["text"] for p in pages_data])
    cleaned_text = TextCleaner.clean_text(all_text)
    sections = TextCleaner.extract_sections(cleaned_text)

    doc_id = os.path.splitext(fname)[0]
    file_chunks = []
    for sec_heading, sec_content in sections:
        c_list = semantic_chunker.semantic_chunk_section(
            doc_id=doc_id, doc_title=fname, doc_type="medical_policy",
            section_id="uploaded", section_heading=sec_heading, content=sec_content
        )
        file_chunks.extend(c_list)

    return file_chunks, total_pages


def format_retrieved_context(chunks):
    """Structured markdown output when LLM is offline."""
    if not chunks:
        return (
            "No relevant policy information was found in the indexed knowledge base. "
            "Please upload relevant policy documents or refine your question."
        )
    lines = ["**📋 Relevant Policy Evidence Found:**\n"]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"**{i}. {chunk.doc_id}** — _{chunk.section_heading}_")
        preview = chunk.content[:220].replace("\n", " ")
        if len(chunk.content) > 220:
            preview += "..."
        lines.append(f"> {preview}\n")
    lines.append(
        "\n_💡 Showing top hybrid-retrieved & cross-encoder reranked policy context._"
    )
    return "\n".join(lines)


# ── Session State ────────────────────────────────────────────────────────────

if "doc_registry" not in st.session_state:
    st.session_state.doc_registry = {}
if "retriever" not in st.session_state:
    st.session_state.retriever = build_retriever(BASE_CHUNKS)
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": (
            "Hello! I'm your **Health Insurance Prior Authorization AI Assistant**. 🏥\n\n"
            "Ask me anything about:\n"
            "- 📋 **Coverage & Policy Rules** — _\"Is total knee replacement covered under PPO?\"_\n"
            "- 🔍 **Medical Necessity Criteria** — _\"What criteria are required for lumbar spine fusion?\"_\n"
            "- 📄 **Prior Auth Documentation** — _\"What records are needed for CPT 27447?\"_\n"
            "- 🧾 **Patient Case Evaluation** — _\"Does John Doe meet prior authorization criteria?\"_\n\n"
            "Upload policy PDFs or DOCX files in the sidebar and click **Submit** to expand my knowledge base!"
        )
    }]


# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
    <h1>🏥 Health Insurance Prior Auth AI</h1>
    <p>Agentic RAG — Hybrid BM25 + Vector Search · Cross-Encoder Reranker · AI Guardrails · Auditable Citations</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar: Upload & Ingestion ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 📄 Upload Policy Documents")
    st.caption("Upload PDF, DOCX, or TXT files. Click **Submit** to ingest.")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    submit_clicked = st.button("📥 Submit & Ingest Documents", type="primary", use_container_width=True,
                                disabled=(not uploaded_files))

    if submit_clicked and uploaded_files:
        results = []
        new_chunks_added = 0
        updated_docs = 0

        progress_bar = st.progress(0, text="Processing documents...")

        for idx, uploaded_file in enumerate(uploaded_files):
            fname = uploaded_file.name
            file_bytes = uploaded_file.getvalue()
            file_hash = compute_file_hash(file_bytes)

            progress_bar.progress((idx + 1) / len(uploaded_files), text=f"Parsing {fname}...")

            # Duplicate check
            if fname in st.session_state.doc_registry:
                existing = st.session_state.doc_registry[fname]
                if existing["hash"] == file_hash:
                    results.append({"file": fname, "status": "⏭️ Already exists (identical)", "chunks": 0, "pages": 0})
                    continue
                else:
                    try:
                        new_file_chunks, total_pages = process_single_file(fname, file_bytes)
                        st.session_state.doc_registry[fname] = {
                            "hash": file_hash, "chunks": new_file_chunks, "pages": total_pages
                        }
                        updated_docs += 1
                        new_chunks_added += len(new_file_chunks)
                        results.append({"file": fname, "status": "🔄 Updated", "chunks": len(new_file_chunks), "pages": total_pages})
                    except Exception as e:
                        results.append({"file": fname, "status": f"❌ Error: {str(e)[:50]}", "chunks": 0, "pages": 0})
                    continue

            # New document ingestion
            try:
                new_file_chunks, total_pages = process_single_file(fname, file_bytes)
                st.session_state.doc_registry[fname] = {
                    "hash": file_hash, "chunks": new_file_chunks, "pages": total_pages
                }
                new_chunks_added += len(new_file_chunks)
                results.append({"file": fname, "status": "✅ Ingested", "chunks": len(new_file_chunks), "pages": total_pages})
            except Exception as e:
                results.append({"file": fname, "status": f"❌ Error: {str(e)[:50]}", "chunks": 0, "pages": 0})

        # Rebuild retriever with updated knowledge base
        if new_chunks_added > 0 or updated_docs > 0:
            all_uploaded_chunks = []
            for doc_info in st.session_state.doc_registry.values():
                all_uploaded_chunks.extend(doc_info["chunks"])
            st.session_state.retriever = build_retriever(BASE_CHUNKS + all_uploaded_chunks)

        progress_bar.empty()

        ingested = sum(1 for r in results if r["status"].startswith("✅"))
        updated = sum(1 for r in results if r["status"].startswith("🔄"))
        skipped = sum(1 for r in results if r["status"].startswith("⏭️"))
        failed = sum(1 for r in results if r["status"].startswith("❌"))

        if failed == 0:
            msg_parts = []
            if ingested: msg_parts.append(f"{ingested} new")
            if updated: msg_parts.append(f"{updated} updated")
            if skipped: msg_parts.append(f"{skipped} skipped (identical)")
            st.success(f"🎉 **Complete!** {', '.join(msg_parts)}. Total {new_chunks_added} chunks indexed.")
        else:
            st.warning(f"⚠️ {ingested} ingested, {updated} updated, {skipped} skipped, {failed} failed.")

        for r in results:
            st.caption(f"  {r['status']}  `{r['file']}`" + (f" — {r['pages']}p, {r['chunks']} chunks" if r['chunks'] else ""))

    # List Indexed Uploaded Documents
    if st.session_state.doc_registry:
        st.markdown("---")
        st.markdown("### 📚 Indexed User Documents")
        for dname, dinfo in st.session_state.doc_registry.items():
            st.markdown(f"""
            <div class="file-item">
                <span class="fname">📄 {dname}</span>
                <span class="fmeta">{dinfo['pages']}p · {len(dinfo['chunks'])} chunks</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Fast System Status (Sub-100ms response)
    st.markdown("### ⚡ System Status")
    ollama_active = OLLAMA.is_available()
    if ollama_active:
        st.markdown(f'<span class="status-badge badge-online">● LLM Active — {OLLAMA.model_name}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge badge-offline">● LLM Offline — High-Speed RAG Mode</span>', unsafe_allow_html=True)

    # Knowledge Base Stats
    uploaded_chunk_count = sum(len(d["chunks"]) for d in st.session_state.doc_registry.values())
    total_chunks = len(BASE_CHUNKS) + uploaded_chunk_count
    policy_count = sum(1 for c in BASE_CHUNKS if c.doc_type == "medical_policy")
    guideline_count = sum(1 for c in BASE_CHUNKS if c.doc_type == "clinical_guideline")
    record_count = sum(1 for c in BASE_CHUNKS if c.doc_type == "patient_record")

    st.markdown(f"""
    <div class="kb-stats">
        <div style="font-weight:600; color:#60a5fa; margin-bottom:6px; font-size:0.85rem;">📚 Knowledge Base Stats</div>
        <div class="stat-row"><span class="stat-label">Total Indexed Chunks</span><span class="stat-value">{total_chunks}</span></div>
        <div class="stat-row"><span class="stat-label">Medical Policies</span><span class="stat-value">{policy_count}</span></div>
        <div class="stat-row"><span class="stat-label">Clinical Guidelines</span><span class="stat-value">{guideline_count}</span></div>
        <div class="stat-row"><span class="stat-label">Patient Case Records</span><span class="stat-value">{record_count}</span></div>
        <div class="stat-row"><span class="stat-label">Uploaded Docs</span><span class="stat-value">{len(st.session_state.doc_registry)}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("BM25 + SentenceTransformer + CrossEncoder Reranker")


# ── Chat Interface ───────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 View Sources & Citations", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="src-title">📄 {src['doc_id']}</div>
                        <div class="src-section">{src['section']} · Relevance Score: {src['score']}</div>
                        <div class="src-snippet">{src['snippet']}</div>
                    </div>
                    """, unsafe_allow_html=True)

if user_prompt := st.chat_input("Ask about coverage, policies, prior auth, or patient cases..."):
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            retriever = st.session_state.retriever

            # 1. Input Guardrails Sanitization
            input_guard = AIGuardrails.sanitize_input(user_prompt)

            if input_guard["is_injection_risk"]:
                answer = "⚠️ Your request was blocked by AI safety guardrails. Please rephrase your question."
                sources_data = []
            else:
                sanitized = input_guard["sanitized_query"]

                # 2. Sub-second Hybrid Search & CrossEncoder Rerank
                reranked_results = retriever.search(sanitized, top_k=4, candidate_k=5, enable_reranker=True)
                retrieved_chunks = [c for c, s in reranked_results]

                # 3. Context & Source Citations
                context_str = "\n---\n".join([
                    f"[Source: {c.doc_id} > {c.section_heading}]\n{c.content}"
                    for c in retrieved_chunks
                ])

                sources_data = []
                for chunk, score in reranked_results:
                    snippet = chunk.content[:160].replace("\n", " ")
                    if len(chunk.content) > 160:
                        snippet += "..."
                    sources_data.append({
                        "doc_id": chunk.doc_id,
                        "section": chunk.section_heading,
                        "score": f"{score * 100:.1f}% ({score:.3f})",
                        "snippet": snippet
                    })

                # 4. Fast Answer Generation or Context Formatting
                system_prompt = (
                    "You are an expert Health Insurance Prior Authorization Assistant.\n"
                    "Answer the user query concisely using ONLY the retrieved policy context below.\n"
                    "Always cite the relevant policy ID and section.\n\n"
                    f"Retrieved Context:\n{context_str}"
                )

                if OLLAMA.is_available():
                    try:
                        llm_out = OLLAMA.generate(sanitized, system_prompt, retrieved_chunks=retrieved_chunks)
                        answer = llm_out["content"]
                    except Exception:
                        answer = format_retrieved_context(retrieved_chunks)
                else:
                    answer = format_retrieved_context(retrieved_chunks)

        st.markdown(answer)

        if sources_data:
            with st.expander("📚 View Sources & Citations", expanded=False):
                for src in sources_data:
                    st.markdown(f"""
                    <div class="source-card">
                        <div class="src-title">📄 {src['doc_id']}</div>
                        <div class="src-section">{src['section']} · Relevance Score: {src['score']}</div>
                        <div class="src-snippet">{src['snippet']}</div>
                    </div>
                    """, unsafe_allow_html=True)

        if input_guard.get("pii_masked"):
            st.caption("🛡️ PII detected and automatically redacted before processing.")

    st.session_state.messages.append({
        "role": "assistant", "content": answer, "sources": sources_data
    })
