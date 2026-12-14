"""
Production-Ready RAG Application with Streamlit, FAISS, HuggingFace Embeddings, and Groq.
Features:
- PDF Extraction (pypdf) & Token-aware Text Chunking (tiktoken + RecursiveCharacterTextSplitter)
- Open-Source Dense Embeddings (sentence-transformers / all-MiniLM-L6-v2)
- Persistent FAISS Vector Database (Save / Reload / Clear)
- Groq LLM Integration with Pre-applied API Key (st.secrets / .env) + User Override & Custom Model Input
- Animated, Vibrant, Responsive Custom CSS UI
- Conversational Chat History & Source Document Citations
"""

import os
import shutil
import hashlib
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load local .env variables if present (ignored safely on Streamlit Cloud)
load_dotenv()

# ---------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & CONSTANTS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NexusRAG • AI Document Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

FAISS_INDEX_DIR = Path("faiss_index_store")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

POPULAR_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "Custom Model ID...",
]


# ---------------------------------------------------------------------------
# 2. CUSTOM CSS: VIBRANT COLORS, GLASSMORPHISM, ANIMATIONS & RESPONSIVENESS
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Injects responsive, vibrant, high-contrast animated styling into the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-card: rgba(18, 25, 43, 0.92);
            --accent-cyan: #22d3ee;
            --accent-violet: #8b5cf6;
            --accent-pink: #ec4899;
            --text-main: #f8fafc;
            --text-secondary: #e2e8f0;
            --border-glow: rgba(34, 211, 238, 0.35);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
            color: var(--text-main) !important;
        }

        /* Animated Background Mesh */
        .stApp {
            background: radial-gradient(circle at 12% 18%, rgba(139, 92, 246, 0.22), transparent 42%),
                        radial-gradient(circle at 88% 82%, rgba(34, 211, 238, 0.16), transparent 42%),
                        linear-gradient(135deg, #070b14 0%, #0f172a 55%, #111827 100%);
            color: var(--text-main) !important;
        }

        /* High-contrast labels, captions, markdown, and widget text */
        p, span, label, div, .stMarkdown, .stCaption, [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: var(--text-secondary) !important;
        }

        h1, h2, h3, h4, .stSidebar h1, .stSidebar h2, .stSidebar h3 {
            color: #f8fafc !important;
        }

        /* Sidebar Styling & high-contrast inputs */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1220 0%, #111c33 100%) !important;
            border-right: 1px solid rgba(139, 92, 246, 0.4);
        }

        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] textarea,
        .stTextInput input,
        .stTextArea textarea {
            background-color: #0f172a !important;
            color: #f8fafc !important;
            border: 1px solid rgba(148, 163, 184, 0.45) !important;
        }

        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
            background-color: #0f172a !important;
            color: #f8fafc !important;
            border-color: rgba(148, 163, 184, 0.45) !important;
        }

        section[data-testid="stSidebar"] [data-baseweb="select"] span {
            color: #f8fafc !important;
        }

        /* Keyframe Animations */
        @keyframes gradientShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        @keyframes floatPulse {
            0%, 100% { transform: translateY(0px); box-shadow: 0 0 14px rgba(34, 211, 238, 0.25); }
            50% { transform: translateY(-3px); box-shadow: 0 0 22px rgba(236, 72, 153, 0.32); }
        }

        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }

        /* Hero Header Banner */
        .hero-banner {
            background: linear-gradient(120deg, rgba(109, 40, 217, 0.42), rgba(219, 39, 119, 0.30), rgba(8, 145, 178, 0.35));
            background-size: 200% 200%;
            animation: gradientShift 9s ease infinite, fadeSlideUp 0.5s ease-out;
            border: 1px solid var(--border-glow);
            border-radius: 18px;
            padding: 1.5rem 1.9rem;
            margin-bottom: 1.4rem;
            backdrop-filter: blur(14px);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
        }

        .hero-title {
            font-size: clamp(1.55rem, 3vw, 2.3rem);
            font-weight: 800;
            background: linear-gradient(90deg, #67e8f9, #f9a8d4, #d8b4fe);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }

        .hero-subtitle {
            color: #f1f5f9 !important;
            font-size: clamp(0.92rem, 1.5vw, 1.05rem);
            margin: 0;
            line-height: 1.55;
        }

        /* Status Pill Badges */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-top: 0.75rem;
            margin-right: 0.5rem;
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(34, 211, 238, 0.55);
            color: #67e8f9 !important;
            animation: floatPulse 4.5s ease-in-out infinite;
        }

        /* Vibrant Action Buttons */
        .stButton > button {
            width: 100%;
            border-radius: 12px;
            border: none;
            padding: 0.65rem 1.15rem;
            font-weight: 700;
            color: #ffffff !important;
            background: linear-gradient(90deg, #7c3aed, #db2777);
            background-size: 200% auto;
            transition: all 0.25s ease;
            box-shadow: 0 4px 16px rgba(219, 39, 119, 0.35);
        }

        .stButton > button:hover {
            background-position: right center;
            transform: translateY(-2px);
            box-shadow: 0 6px 22px rgba(34, 211, 238, 0.45);
            color: #ffffff !important;
        }

        /* Chat Message Containers - solid high contrast */
        div[data-testid="stChatMessage"] {
            background: var(--bg-card) !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 16px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            animation: fadeSlideUp 0.3s ease-out;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] code {
            color: #f8fafc !important;
        }

        /* Alert / Error / Success / Warning boxes */
        [data-testid="stAlert"] {
            background-color: rgba(30, 41, 59, 0.95) !important;
            color: #f8fafc !important;
            border-radius: 12px;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlert"] code {
            color: #f8fafc !important;
        }

        /* Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(34, 211, 238, 0.32);
            border-radius: 14px;
            padding: 0.85rem 1rem;
        }

        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
        }

        /* Inline code pills */
        code {
            background-color: rgba(30, 41, 59, 0.95) !important;
            color: #67e8f9 !important;
            padding: 0.15rem 0.4rem;
            border-radius: 6px;
        }

        /* Responsive Tweaks for Mobile/Tablet */
        @media (max-width: 768px) {
            .hero-banner {
                padding: 1.1rem 1.25rem;
                border-radius: 14px;
            }
            .status-badge {
                font-size: 0.74rem;
                padding: 4px 10px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 3. CACHED EMBEDDING MODEL LOADER (OPEN-SOURCE)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Loads and caches the open-source HuggingFace sentence-transformer model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# 4. API KEY & SESSION STATE MANAGEMENT
# ---------------------------------------------------------------------------
def get_default_groq_api_key() -> str:
    """Safely retrieves pre-applied Groq API key from Streamlit Secrets or .env."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def init_session_state() -> None:
    """Initializes all required Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **NexusRAG**! Upload one or more PDF documents in the sidebar, "
                    "click **Process & Index PDFs**, and ask any question grounded in your files."
                ),
                "sources": [],
            }
        ]
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "token_count" not in st.session_state:
        st.session_state.token_count = 0

    # Auto-load persisted FAISS index from disk if available on startup
    if st.session_state.vector_store is None and FAISS_INDEX_DIR.exists():
        try:
            embeddings = get_embedding_model()
            st.session_state.vector_store = FAISS.load_local(
                str(FAISS_INDEX_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            meta_file = FAISS_INDEX_DIR / "meta.txt"
            if meta_file.exists():
                lines = meta_file.read_text(encoding="utf-8").splitlines()
                if len(lines) >= 3:
                    st.session_state.indexed_files = lines[0].split("|") if lines[0] else []
                    st.session_state.chunk_count = int(lines[1])
                    st.session_state.token_count = int(lines[2])
        except Exception:
            # If index is corrupted or incompatible, ignore and allow fresh creation
            st.session_state.vector_store = None


# ---------------------------------------------------------------------------
# 5. PDF EXTRACTION, TOKENIZATION, CHUNKING & FAISS PERSISTENCE
# ---------------------------------------------------------------------------
def extract_pdf_documents(uploaded_files) -> List[Document]:
    """Extracts text page-by-page from uploaded PDF files with page metadata."""
    documents: List[Document] = []
    for uploaded_file in uploaded_files:
        try:
            reader = PdfReader(uploaded_file)
            for page_idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                cleaned_text = text.strip()
                if cleaned_text:
                    documents.append(
                        Document(
                            page_content=cleaned_text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_idx + 1,
                            },
                        )
                    )
        except Exception as exc:
            st.error(f"Failed to read `{uploaded_file.name}`: {exc}")
    return documents


def chunk_and_tokenize_documents(
    documents: List[Document], chunk_size_tokens: int = 512, chunk_overlap_tokens: int = 64
) -> Tuple[List[Document], int]:
    """
    Tokenizes and splits documents using tiktoken (cl100k_base) token counting
    so every chunk respects exact token boundaries before embedding.
    """
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    total_tokens = sum(len(encoding.encode(doc.page_content)) for doc in documents)

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size_tokens,
        chunk_overlap=chunk_overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    return chunks, total_tokens


def build_and_persist_faiss(
    chunks: List[Document], file_names: List[str], total_tokens: int
) -> FAISS:
    """Embeds document chunks using open-source embeddings and saves FAISS locally."""
    embeddings = get_embedding_model()
    vector_store = FAISS.from_documents(chunks, embeddings)

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(FAISS_INDEX_DIR))

    meta_file = FAISS_INDEX_DIR / "meta.txt"
    meta_content = f"{'|'.join(file_names)}\n{len(chunks)}\n{total_tokens}"
    meta_file.write_text(meta_content, encoding="utf-8")
    return vector_store


def clear_faiss_storage() -> None:
    """Clears both session state and on-disk FAISS persistence."""
    st.session_state.vector_store = None
    st.session_state.indexed_files = []
    st.session_state.chunk_count = 0
    st.session_state.token_count = 0
    if FAISS_INDEX_DIR.exists():
        shutil.rmtree(FAISS_INDEX_DIR, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. GROQ RAG QUERY ENGINE (WITH FALLBACK API KEY LOGIC)
# ---------------------------------------------------------------------------
def query_rag_pipeline(
    question: str,
    vector_store: FAISS,
    model_name: str,
    primary_api_key: str,
    fallback_api_key: str,
    temperature: float = 0.2,
    top_k: int = 4,
) -> Tuple[str, List[Document]]:
    """
    Retrieves top-k relevant chunks from FAISS and generates an answer via Groq.
    If the pre-applied API key fails (rate limit / invalid / expired), automatically
    falls back to the user-supplied API key if provided.
    """
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(question)

    context_blocks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        src = doc.metadata.get("source", "Document")
        page = doc.metadata.get("page", "?")
        context_blocks.append(f"[Source {idx}: {src} | Page {page}]\n{doc.page_content}")
    context_text = "\n\n---\n\n".join(context_blocks)

    # Include brief recent conversation memory for follow-up continuity
    recent_history = ""
    for msg in st.session_state.messages[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        recent_history += f"{role}: {msg['content']}\n"

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert AI Document Assistant. Answer the user's question accurately "
                "using ONLY the provided document context. Cite source numbers or page numbers when helpful. "
                "If the answer cannot be found in the context, clearly state that the uploaded PDFs do not "
                "contain that information rather than guessing.",
            ),
            (
                "human",
                "Recent Conversation:\n{history}\n\n"
                "Retrieved Document Context:\n{context}\n\n"
                "User Question: {question}",
            ),
        ]
    )

    # Build ordered list of candidate API keys (user override first if explicitly entered, or fallback)
    candidate_keys: List[Tuple[str, str]] = []
    if primary_api_key:
        candidate_keys.append(("Pre-applied API Key", primary_api_key))
    if fallback_api_key and fallback_api_key != primary_api_key:
        candidate_keys.append(("Custom User API Key", fallback_api_key))

    if not candidate_keys:
        raise ValueError(
            "No Groq API Key found. Please enter your Groq API key in the sidebar."
        )

    last_error: Optional[Exception] = None
    for key_label, api_key in candidate_keys:
        try:
            llm = ChatGroq(
                api_key=api_key,
                model_name=model_name,
                temperature=temperature,
                max_tokens=1536,
            )
            chain = prompt_template | llm
            response = chain.invoke(
                {
                    "history": recent_history,
                    "context": context_text,
                    "question": question,
                }
            )
            return str(response.content), retrieved_docs
        except Exception as exc:
            last_error = exc
            if len(candidate_keys) > 1 and key_label == "Pre-applied API Key":
                st.toast(
                    "Pre-applied API key failed; switching automatically to your custom API key...",
                    icon="🔄",
                )
                continue
            break

    raise RuntimeError(f"Groq API request failed: {last_error}")


# ---------------------------------------------------------------------------
# 7. MAIN APPLICATION UI
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    init_session_state()

    default_api_key = get_default_groq_api_key()

    # ---------------------- SIDEBAR CONFIGURATION ----------------------
    with st.sidebar:
        st.markdown("## ⚙️ Control Center")
        st.caption("Configure open-source models, API keys & knowledge base")

        # 1. Open-Source Model Selector + Custom Input
        st.markdown("### 🧠 Open-Source LLM (Groq)")
        selected_preset = st.selectbox(
            "Choose an Open-Source Model",
            options=POPULAR_GROQ_MODELS,
            index=0,
            help="Select a Groq-hosted open-source model or choose 'Custom Model ID...' to type any model name.",
        )

        if selected_preset == "Custom Model ID...":
            active_model = st.text_input(
                "Enter Custom Groq Model Name",
                value="openai/gpt-oss-120b",
                placeholder="e.g., qwen/qwen3-32b or openai/gpt-oss-120b",
            ).strip()
        else:
            active_model = st.text_input(
                "Active Model ID (Editable)",
                value=selected_preset,
                help="You can directly edit or override the model identifier here.",
            ).strip()

        # 2. API Key Configuration (Pre-applied + User Fallback Override)
        st.markdown("### 🔑 Groq API Key")
        if default_api_key:
            st.success("Pre-applied system API key detected.", icon="✅")
            use_custom_first = st.checkbox(
                "Override with my own API key",
                value=False,
                help="If unchecked, the app uses the pre-applied key first and automatically falls back to your key if needed.",
            )
        else:
            st.warning("No pre-applied key found. Enter your Groq key below.", icon="⚠️")
            use_custom_first = True

        user_groq_key = st.text_input(
            "Your Groq API Key (Fallback / Override)",
            type="password",
            placeholder="gsk_...",
            help="Get a free API key at console.groq.com. Used automatically if the pre-applied key fails.",
        ).strip()

        # Determine priority order
        if use_custom_first and user_groq_key:
            primary_key, fallback_key = user_groq_key, default_api_key
        else:
            primary_key, fallback_key = default_api_key, user_groq_key

        with st.expander("🎛️ RAG & Generation Parameters", expanded=False):
            chunk_size = st.slider("Chunk Size (Tokens)", 200, 1024, 512, step=64)
            chunk_overlap = st.slider("Chunk Overlap (Tokens)", 0, 200, 64, step=16)
            top_k = st.slider("Retrieved Context Chunks (Top-K)", 1, 8, 4)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, step=0.05)

        st.markdown("---")

        # 3. PDF Upload & Vector Indexing
        st.markdown("### 📄 Knowledge Base (PDF)")
        uploaded_pdfs = st.file_uploader(
            "Upload PDF Document(s)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to extract, tokenize, embed, and store in FAISS.",
        )

        col_idx, col_clr = st.columns(2)
        with col_idx:
            process_clicked = st.button("🚀 Index PDFs", use_container_width=True)
        with col_clr:
            clear_clicked = st.button("🗑️ Reset DB", use_container_width=True)

        if clear_clicked:
            clear_faiss_storage()
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": "Vector database cleared. Upload new PDFs whenever you're ready!",
                    "sources": [],
                }
            ]
            st.rerun()

        if process_clicked:
            if not uploaded_pdfs:
                st.error("Please upload at least one PDF file first.")
            else:
                with st.status("Building Open-Source FAISS Vector Index...", expanded=True) as status:
                    st.write("📖 Extracting text from PDF pages...")
                    raw_docs = extract_pdf_documents(uploaded_pdfs)

                    if not raw_docs:
                        status.update(label="Extraction failed!", state="error")
                        st.error("No readable text found in the uploaded PDFs (scanned image PDFs need OCR).")
                    else:
                        st.write("✂️ Tokenizing & splitting into semantic chunks...")
                        chunks, total_tokens = chunk_and_tokenize_documents(
                            raw_docs,
                            chunk_size_tokens=chunk_size,
                            chunk_overlap_tokens=chunk_overlap,
                        )

                        st.write("🧬 Generating embeddings (`all-MiniLM-L6-v2`) & saving FAISS index...")
                        file_names = [f.name for f in uploaded_pdfs]
                        vs = build_and_persist_faiss(chunks, file_names, total_tokens)

                        st.session_state.vector_store = vs
                        st.session_state.indexed_files = file_names
                        st.session_state.chunk_count = len(chunks)
                        st.session_state.token_count = total_tokens

                        status.update(
                            label=f"Indexed {len(chunks)} chunks across {len(file_names)} PDF(s)!",
                            state="complete",
                        )
                        st.rerun()

    # ---------------------- MAIN WORKSPACE AREA ----------------------
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1 class="hero-title">⚡ NexusRAG • Open-Source PDF Intelligence</h1>
            <p class="hero-subtitle">
                Extract, tokenize, and embed PDFs locally into <strong>FAISS</strong> using open-source HuggingFace models,
                and query them at ultra-low latency with <strong>Groq</strong>.
            </p>
            <div>
                <span class="status-badge">🤖 Model: {active_model or "Not Set"}</span>
                <span class="status-badge">🗄️ Vector DB: FAISS ({st.session_state.chunk_count} chunks)</span>
                <span class="status-badge">🧬 Embeddings: all-MiniLM-L6-v2</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Metrics Dashboard Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed PDFs", len(st.session_state.indexed_files))
    m2.metric("Vector Chunks", st.session_state.chunk_count)
    m3.metric("Total Tokens", f"{st.session_state.token_count:,}")
    m4.metric(
        "Index Status",
        "Ready ✅" if st.session_state.vector_store is not None else "Awaiting PDF ⏳",
    )

    if st.session_state.indexed_files:
        with st.expander("📚 Active Documents in FAISS Store", expanded=False):
            for idx, fname in enumerate(st.session_state.indexed_files, start=1):
                st.markdown(f"**{idx}.** `{fname}`")

    st.markdown("---")

    # Render Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("🔍 View Retrieved Context & Citations"):
                    for i, src in enumerate(message["sources"], start=1):
                        st.markdown(
                            f"**Chunk {i} — `{src['source']}` (Page {src['page']})**"
                        )
                        st.caption(src["snippet"])

    # Chat Input Box
    user_prompt = st.chat_input("Ask a question about your uploaded PDF documents...")

    if user_prompt:
        if st.session_state.vector_store is None:
            st.warning("⚠️ Please upload and index at least one PDF document in the sidebar first.")
        elif not active_model:
            st.warning("⚠️ Please specify an open-source Groq model name in the sidebar.")
        else:
            # Append and display user message
            st.session_state.messages.append(
                {"role": "user", "content": user_prompt, "sources": []}
            )
            with st.chat_message("user"):
                st.markdown(user_prompt)

            # Generate assistant response
            with st.chat_message("assistant"):
                with st.spinner(f"Retrieving context & querying `{active_model}` via Groq..."):
                    try:
                        answer, source_docs = query_rag_pipeline(
                            question=user_prompt,
                            vector_store=st.session_state.vector_store,
                            model_name=active_model,
                            primary_api_key=primary_key,
                            fallback_api_key=fallback_key,
                            temperature=temperature,
                            top_k=top_k,
                        )
                        st.markdown(answer)

                        formatted_sources = [
                            {
                                "source": d.metadata.get("source", "PDF"),
                                "page": d.metadata.get("page", "?"),
                                "snippet": d.page_content[:350] + ("..." if len(d.page_content) > 350 else ""),
                            }
                            for d in source_docs
                        ]

                        if formatted_sources:
                            with st.expander("🔍 View Retrieved Context & Citations"):
                                for i, src in enumerate(formatted_sources, start=1):
                                    st.markdown(
                                        f"**Chunk {i} — `{src['source']}` (Page {src['page']})**"
                                    )
                                    st.caption(src["snippet"])

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": formatted_sources,
                            }
                        )
                    except Exception as err:
                        error_msg = f"❌ **Error:** {err}"
                        st.error(error_msg)
                        st.session_state.messages.append(
                            {"role": "assistant", "content": error_msg, "sources": []}
                        )


if __name__ == "__main__":
    main()
