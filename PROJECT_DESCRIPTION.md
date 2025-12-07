# The Binding of Isaac Synergies — RAG-powered Q&A Bot

## Project Overview
This project demonstrates a small Retrieval-Augmented Generation (RAG) application: a Streamlit-based Q&A assistant focused on item synergies from the game "The Binding of Isaac." The app demonstrates building a compact RAG pipeline using local or serverless Hugging Face models for embeddings and generation, storing document vectors in a local Weaviate instance, and answering user questions by retrieving and synthesizing relevant context.

## Main Idea
- Provide accurate, context-grounded answers to user queries by combining a vector store (Weaviate) with an LLM chat model.
- Keep the project runnable on a single machine using Docker for Weaviate and optional local models; also support Hugging Face serverless API usage.
- Showcase key RAG building blocks: query expansion, vector search, context assembly, and LLM-based answer synthesis constrained to retrieved context.

## Core Concepts
- Embeddings: Convert text passages into high-dimensional vectors so that semantically similar passages are near each other.
- Vector Database: Store and search document vectors (Weaviate used here) to retrieve relevant passages for a query.
- Query Expansion: Rephrase or expand user queries to improve recall from the vector store.
- RAG: Combine retrieved context with an LLM to produce focused answers that cite or rely only on the provided context.

## Design Details
- Frontend: `streamlit` chat UI running in the main Python script (`rag_practical_task.py`). Chat history is stored in `st.session_state`.
- Orchestration: A small load-time routine (`load_model()`) boots required components:
  - Ensures a local Weaviate Docker container is running
  - Initializes embeddings provider (local SentenceTransformers wrapper or HF serverless wrapper)
  - Initializes the chat model client (ChatOpenAI wrapper pointing to HF router)
  - Creates a collection in Weaviate and ingests example documents with precomputed vectors
- RAG Pipeline (per user query):
  1. Expand the user query with a small prompt chain
  2. Embed the expanded query
  3. Query Weaviate for nearest vectors
  4. Concatenate top-K retrieved passages into a context block
  5. Ask the chat model to answer using only the provided context

## Dataset Concept
- The dataset in this project is a compact, synthetic corpus of game-item synergy descriptions (about 35 examples). Each document contains `title` and `content` fields.
- Intended as a demonstration dataset; content is short paragraphs describing item interactions and synergies.
- Embeddings are computed per `content` and stored together with the document properties in Weaviate.

## System Technical Details
- Language: Python 3.x
- Primary libraries and tools:
  - Streamlit — UI and chat front-end
  - Weaviate — vector database (run via Docker container)
  - Sentence Transformers (`sentence-transformers`) — optional local embeddings
  - Transformers / Hugging Face pipelines — optional local LLM wrapper
  - Hugging Face `InferenceClient` — optional serverless embeddings/generation
  - LangChain-like wrappers (lightweight): prompt templates, runnable wrappers for local HF pipelines, and small output parsers
  - `docker` — required to run Weaviate
- Key components in `rag_practical_task.py`:
  - `LocalHuggingFaceEmbeddings` — wrapper to use `SentenceTransformer` with the project.
  - `LocalHuggingFaceChatModel` — Runnable wrapper around a HF text-generation pipeline that returns LangChain-like messages.
  - `HFServerlessEmbeddings` — wrapper around `huggingface_hub.InferenceClient` for feature extraction.
  - Weaviate collection lifecycle: stop/remove existing container → launch container → create collection schema → batch insert objects with `content_vector` and generated UUIDs.
  - Query-time chains: query expansion prompt and answer generation prompt (both implemented as `ChatPromptTemplate` pipelines).

## Requirements
- System prerequisites:
  - Docker installed and running (used to host a local Weaviate instance)
  - Python 3.8+ and pip
  - Network access to Hugging Face APIs if using `hf_api` sources
- Python dependencies (representative):
  - streamlit
  - weaviate-client
  - sentence-transformers
  - transformers
  - huggingface-hub
  - langchain-core or compatible runtime (lightweight wrappers are used in the script)
  - python-dotenv
  - psutil, keyboard (used for shutdown flow)

- Environment variables (when using Hugging Face serverless APIs):
  - `HUGGINGFACE_API_TOKEN` — required for HF serverless endpoints
- Optional (Azure integration commented in code):
  - `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` if switching to Azure embeddings

## Security & Privacy
- The sample dataset is synthetic and safe to distribute.
- When using cloud APIs, API tokens must be stored in a `.env` or environment and never committed to VCS.
- The default example script writes a template `.env` if missing — replace the placeholder token with a valid key before running.

## Limitations
- Small demo dataset: Not suitable as a production knowledge base.
- HF rate limits / model availability: Serverless HF endpoints may rate-limit or change model names. The script contains fallback comments for model names.
- Local LLMs: Running large models locally is resource intensive; local `gemma` or other models may require GPU and/or large memory. The code uses CPU-safe defaults but large models will be slow.
- Weaviate configuration is minimal — the vector store runs with `DEFAULT_VECTORIZER_MODULE=none` and expects self-provided vectors. Index performance depends on Docker host resources.
- The RAG answer strictly uses retrieved context, but the answer quality depends heavily on retrieval precision and context size.

## How to Run (quick guide)
1. Ensure Docker is running on your machine.
2. Create a Python venv and install requirements, for example:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

3. Add your HF token to a `.env` file or set it in the environment:

```powershell
setx HUGGINGFACE_API_TOKEN "<your_token>"
```

4. Start the Streamlit app:

```powershell
streamlit run rag_practical_task.py
```

5. Open the Streamlit UI in the browser and ask questions in the chat box.

## Next Steps & Suggestions
- Expand the dataset with more documents and canonical sources for higher coverage.
- Add evaluation tests that check retrieval accuracy and answer fidelity on a set of held-out questions.
- Add persistence for embeddings to avoid recomputing on every run and support incremental ingestion.
- Add more robust error handling for API rate limits, model loading failures, and Docker container issues.

---

This document was generated to describe the RAG demo project located at the repository root. For edits or expansion, tell me what sections you'd like to adjust or extend.