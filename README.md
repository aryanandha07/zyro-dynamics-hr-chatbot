# Zyro Dynamics · HR Help Desk RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot built for **Zyro Dynamics HR Policy Q&A**, matching the verified Kaggle solution pipeline (**86.84/100** evaluation score) and ready for **Streamlit Community Cloud** deployment.

---

## Verified Pipeline Architecture

| Component | Configuration |
| --- | --- |
| **Document Corpus** | `zyro-dynamics-hr-corpus/*.pdf` loaded via `PyPDFLoader` (`source` = filename, `page` = 1-indexed) |
| **Text Splitter** | `RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120, separators=["\n\n", "\n", ". ", " ", ""])` |
| **Embeddings** | `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` (CPU) |
| **Vector Store** | `FAISS` |
| **Retriever** | MMR (`search_type="mmr"`, `k=6`, `fetch_k=20`, `lambda_mult=0.6`) |
| **LLM** | `ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")` |
| **Guardrail Layer 1** | FAISS L2 distance cutoff `SCORE_THRESHOLD = 1.60` (blocks off-topic queries before LLM call) |
| **Guardrail Layer 2** | Strict system prompt requiring context-only plain-text answers or polite refusal |
| **Observability** | LangSmith tracing (`LANGCHAIN_PROJECT="zyro-rag-challenge"`, `@traceable(name="zyro_hr_streamlit")`) |
| **Kaggle Score** | **86.84 / 100** |

---

## Repository Structure

```text
zyro-dynamics-hr-chatbot/
├── app.py                              # Streamlit chat interface & guarded RAG pipeline
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud
├── .gitignore                          # Excludes .env, .streamlit/secrets.toml, venv, caches
├── .streamlit/
│   └── secrets.toml.example            # Template for Streamlit Cloud Secrets
├── zyro-dynamics-hr-corpus/            # Place Zyro Dynamics HR policy PDFs here
└── README.md
```

---

## Run Locally

### 1. Add the HR Policy PDFs
Place all Zyro Dynamics HR policy PDFs inside `zyro-dynamics-hr-corpus/`.

### 2. Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Secrets
Create either `.streamlit/secrets.toml` (copied from `.streamlit/secrets.toml.example`) or a `.env` file in the repository root:

```env
GOOGLE_API_KEY=your_google_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=zyro-rag-challenge
```

### 4. Launch the App
```bash
streamlit run app.py
```

---

## Deploy on Streamlit Community Cloud (`share.streamlit.io`)

1. Push this repository (including the PDFs inside `zyro-dynamics-hr-corpus/`) to GitHub. Confirm `.env` and `.streamlit/secrets.toml` are **not** committed.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and paste the contents of `.streamlit/secrets.toml.example` with your real keys:
   ```toml
   GOOGLE_API_KEY = "your_real_google_api_key"
   LANGCHAIN_API_KEY = "your_real_langsmith_api_key"
   LANGCHAIN_TRACING_V2 = "true"
   LANGCHAIN_PROJECT = "zyro-rag-challenge"
   ```
5. Click **Deploy**. On first boot, `@st.cache_resource` automatically loads and indexes `zyro-dynamics-hr-corpus/` into FAISS.
