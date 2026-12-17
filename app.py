"""
Zyro Dynamics · HR Help Desk RAG Chatbot
---------------------------------------
Production Streamlit app matching the verified Kaggle RAG pipeline (86.84/100):
  - PyPDFLoader on `zyro-dynamics-hr-corpus/` (filename `source`, 1-indexed `page`)
  - RecursiveCharacterTextSplitter (chunk_size=700, chunk_overlap=120)
  - HuggingFaceEmbeddings (`sentence-transformers/all-MiniLM-L6-v2`) + FAISS
  - MMR retrieval (k=6, fetch_k=20, lambda_mult=0.6)
  - Two-layer out-of-scope guardrail:
      1) FAISS L2 distance cutoff (SCORE_THRESHOLD = 1.60)
      2) Strict grounded system prompt with polite refusal rule
  - ChatGoogleGenerativeAI (`gemini-3.5-flash-lite`) via LCEL
  - LangSmith tracing via `@traceable(name="zyro_hr_streamlit")`
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable


# ---------------------------------------------------------------------------
# Verified Pipeline Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "zyro-dynamics-hr-corpus"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.5-flash-lite"

MMR_K = 6
MMR_FETCH_K = 20
MMR_LAMBDA_MULT = 0.6

# FAISS IndexFlatL2 returns squared L2 distance (lower = closer)
SCORE_THRESHOLD = 1.60

LANGSMITH_PROJECT = "zyro-rag-challenge"

REFUSAL_MESSAGE = (
    "I can only answer questions related to Zyro Dynamics HR policies. "
    "I cannot help with that request, as it falls outside our HR policy documents."
)

SYSTEM_PROMPT = f"""You are the official Zyro Dynamics HR Help Desk Assistant.
Answer the user's question concisely in plain text STRICTLY using ONLY the retrieved HR policy context below.

Strict Rules:
1. Grounding: Never invent facts, numbers, or rules not explicitly present in the context.
2. Concise Plain Text: Keep answers clear, direct, and in plain text. Cite policy names/pages where helpful.
3. Out-of-Scope / Unsupported Questions: If the question is unrelated to Zyro Dynamics HR policies OR the retrieved context does not contain the answer, respond with this exact polite refusal message and nothing else:
{REFUSAL_MESSAGE}

Retrieved HR Policy Context:
{{context}}
"""


# ---------------------------------------------------------------------------
# Environment & Secrets Setup (`st.secrets` first, `.env` fallback)
# ---------------------------------------------------------------------------
def configure_secrets() -> None:
    """Load secrets from `st.secrets` first, falling back to `.env`."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ[key] = str(value)
    except Exception:
        # Local runs without `.streamlit/secrets.toml` fall back cleanly to `.env`
        pass

    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    os.environ.setdefault("LANGCHAIN_PROJECT", LANGSMITH_PROJECT)
    if os.environ.get("LANGCHAIN_API_KEY"):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")


# ---------------------------------------------------------------------------
# Cached Corpus Loading & FAISS Indexing
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Indexing Zyro Dynamics HR policy corpus...")
def build_vectorstore() -> Tuple[Optional[FAISS], int, int]:
    """
    Load all PDFs from `zyro-dynamics-hr-corpus/`, split into chunks,
    and build an in-memory FAISS vector store.
    Returns `(vectorstore, pdf_count, chunk_count)`.
    """
    if not CORPUS_DIR.exists():
        return None, 0, 0

    pdf_paths = sorted(CORPUS_DIR.rglob("*.pdf"))
    if not pdf_paths:
        return None, 0, 0

    documents: List[Document] = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for doc in pages:
            raw_page = doc.metadata.get("page", 0)
            doc.metadata["source"] = pdf_path.name
            doc.metadata["page"] = int(raw_page) + 1
            documents.append(doc)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
    )
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(pdf_paths), len(chunks)


@st.cache_resource(show_spinner="Connecting to Gemini...")
def load_llm(api_key: str) -> ChatGoogleGenerativeAI:
    """Initialize and cache the Gemini LLM client."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=api_key,
        temperature=0.0,
    )


def format_docs(docs: List[Document]) -> str:
    """Format retrieved chunks with filename and 1-indexed page headers."""
    parts: List[str] = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Unknown.pdf")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{idx}] {source} (Page {page})\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


def extract_citations(docs: List[Document], snippet_chars: int = 260) -> List[Dict[str, Any]]:
    """Convert retrieved Documents into clean citation dicts for the UI."""
    citations: List[Dict[str, Any]] = []
    for doc in docs:
        cleaned = " ".join(doc.page_content.split())
        snippet = (
            cleaned[:snippet_chars].rstrip() + "..."
            if len(cleaned) > snippet_chars
            else cleaned
        )
        citations.append(
            {
                "filename": doc.metadata.get("source", "Unknown.pdf"),
                "page": doc.metadata.get("page", "?"),
                "snippet": snippet,
            }
        )
    return citations


# ---------------------------------------------------------------------------
# Guarded RAG Execution (LangSmith-Traced)
# ---------------------------------------------------------------------------
@traceable(name="zyro_hr_streamlit", run_type="chain")
def answer_hr_question(
    query: str,
    vectorstore: FAISS,
    llm: ChatGoogleGenerativeAI,
) -> Dict[str, Any]:
    """
    Execute the 2-layer guarded RAG pipeline:
      Layer 1: FAISS L2 distance cutoff (`SCORE_THRESHOLD = 1.60`)
      Layer 2: MMR retrieval (k=6, fetch_k=20, lambda_mult=0.6) + strict prompt
    """
    clean_query = query.strip()

    # Layer 1 Guardrail: Pre-LLM L2 similarity cutoff
    top_matches = vectorstore.similarity_search_with_score(clean_query, k=1)
    top_distance = float(top_matches[0][1]) if top_matches else float("inf")

    if top_distance > SCORE_THRESHOLD:
        return {
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "is_refused": True,
            "top_distance": top_distance,
        }

    # MMR Retrieval
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": MMR_K,
            "fetch_k": MMR_FETCH_K,
            "lambda_mult": MMR_LAMBDA_MULT,
        },
    )
    retrieved_docs = retriever.invoke(clean_query)
    context_text = format_docs(retrieved_docs)

    # LCEL Generation Chain (Layer 2 Prompt Guardrail)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    chain = (
        {
            "context": RunnableLambda(lambda x: x["context"]),
            "question": RunnableLambda(lambda x: x["question"]),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    answer_text = chain.invoke(
        {"context": context_text, "question": clean_query}
    ).strip()

    # Detect Layer 2 refusal
    is_refused = (
        answer_text == REFUSAL_MESSAGE
        or "falls outside our hr policy documents" in answer_text.lower()
        or "can only answer questions related to zyro dynamics hr policies"
        in answer_text.lower()
    )

    return {
        "answer": answer_text,
        "sources": [] if is_refused else extract_citations(retrieved_docs),
        "is_refused": is_refused,
        "top_distance": top_distance,
    }


def render_message_extras(msg: Dict[str, Any]) -> None:
    """Display either out-of-scope badge or expandable Sources & Citations."""
    if msg.get("is_refused"):
        st.info("Out of scope — no HR policy cited.", icon="🛡️")
        return

    sources = msg.get("sources") or []
    if not sources:
        return

    with st.expander(f"Sources & Citations ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            st.markdown(f"**{idx}. `{src['filename']}` · Page {src['page']}**")
            st.caption(src["snippet"])
            if idx < len(sources):
                st.divider()


# ---------------------------------------------------------------------------
# Streamlit App Layout
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Zyro Dynamics · HR Help Desk",
        page_icon="💼",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    configure_secrets()
    vectorstore, pdf_count, chunk_count = build_vectorstore()

    # Sidebar: Pipeline Specs & Quick-Test Buttons
    with st.sidebar:
        st.header("Pipeline Specs")
        c1, c2 = st.columns(2)
        c1.metric("PDFs", pdf_count)
        c2.metric("Chunks", chunk_count)

        st.markdown(
            f"""
- **Chunking:** `{CHUNK_SIZE}` / `{CHUNK_OVERLAP}`
- **Embeddings:** `all-MiniLM-L6-v2`
- **Retriever:** MMR (`k={MMR_K}`, `fetch_k={MMR_FETCH_K}`, `λ={MMR_LAMBDA_MULT}`)
- **LLM:** `{LLM_MODEL}`
- **L2 Cutoff:** `{SCORE_THRESHOLD:.2f}`
            """.strip()
        )

        st.divider()
        st.subheader("Quick-Test Questions")
        quick_questions = [
            "How much Earned Leave can I carry forward to next year?",
            "What is the hotel and daily allowance for international travel?",
            "Who won the last IPL?",
        ]
        for q in quick_questions:
            if st.button(q, use_container_width=True):
                st.session_state["pending_query"] = q

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    # Main Chat Header
    st.title("Zyro Dynamics · HR Help Desk")
    st.caption(
        "Grounded HR policy assistant powered by FAISS MMR retrieval, "
        "Gemini, and two-layer out-of-scope guardrails."
    )

    # Validate corpus and API key before accepting queries
    if vectorstore is None:
        st.error(
            "No PDFs found in `zyro-dynamics-hr-corpus/`. "
            "Please add the Zyro Dynamics HR policy PDFs to `zyro-dynamics-hr-corpus/` "
            "and restart the app."
        )
        st.stop()

    google_api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not google_api_key or google_api_key == "your_google_api_key_here":
        st.error(
            "`GOOGLE_API_KEY` is missing. Add it to `.streamlit/secrets.toml` "
            "(or `.env` for local testing) and reload."
        )
        st.stop()

    llm = load_llm(google_api_key)

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am the **Zyro Dynamics HR Help Desk** assistant. "
                    "Ask me anything about Zyro Dynamics HR policies."
                ),
                "sources": [],
                "is_refused": False,
            }
        ]

    # Render chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_message_extras(msg)

    # Handle new user message or quick-test button click
    user_query = st.chat_input("Ask a question about Zyro Dynamics HR policies...")
    if not user_query and st.session_state.get("pending_query"):
        user_query = st.session_state.pop("pending_query")

    if user_query:
        st.session_state["messages"].append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Searching HR policy documents..."):
                result = answer_hr_question(
                    query=user_query,
                    vectorstore=vectorstore,
                    llm=llm,
                )

            st.markdown(result["answer"])
            assistant_entry = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "is_refused": result["is_refused"],
            }
            render_message_extras(assistant_entry)

        st.session_state["messages"].append(assistant_entry)


if __name__ == "__main__":
    main()
