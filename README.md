# Insurance advisor agent

An AI insurance advisor. Users chat with it to find insurance products, and it answers questions about policy terms from the policy documents (RAG).

## Architecture

```mermaid
flowchart LR
    ui["React frontend<br/>:5173"] -->|"/api"| api["FastAPI agent-service<br/>:8001"]
    api --> router["LangGraph<br/>intent router"]
    router --> advisor["Insurance advisor agent"]
    router --> chitchat["Chitchat agent"]
    router --> other["Claim, human handoff,<br/>fallback replies"]
    advisor -->|"product search"| pg[("PostgreSQL 16")]
    advisor -->|"policy clause search"| milvus[("Milvus 3")]
    api -->|"conversation state"| pg
    ingest["scripts/ingest_rag.py"] -->|"PDF → chunks → vectors"| milvus
```

- **Chat:** the frontend sends each message to `POST /api/v1/chat` and receives the answer as a stream (SSE). A LangGraph graph asks the LLM (DeepSeek) to classify the message, then routes it to the insurance advisor agent, the chitchat agent, or a claim, human handoff or fallback reply. Conversation state is saved in PostgreSQL by a LangGraph checkpointer.
- **Advisor tools:** `query_candidate_products` reads the product catalog in PostgreSQL; `retrieve_insurance_clause` searches the policy documents.
- **Knowledge base:** `scripts/ingest_rag.py` converts each policy PDF to Markdown with MinerU, splits it by headings into parent sections (stored in PostgreSQL) and 500-character child chunks (stored in Milvus with Ollama `qwen3-embedding:0.6b` vectors and BM25 sparse vectors).
- **Retrieval:** hybrid dense and sparse search in Milvus, filtered by product and reranked with DashScope `gte-rerank-v2`; the matching parent sections are then loaded from PostgreSQL.

Tech stack: Python 3.14, FastAPI, LangChain, LangGraph, SQLAlchemy, PostgreSQL 16, Milvus 3, Ollama, DeepSeek, DashScope, MinerU, React 18, Ant Design 5, Vite, Docker Compose.

```text
agent-service/   FastAPI app: app/agents (LangGraph), app/rag, app/modules (chat, chat threads, products)
frontend/        React + Ant Design web app
deploy/          Docker Compose for PostgreSQL, Milvus (with etcd and MinIO) and Attu; database init scripts
```

## Getting started

Requirements: Docker, [uv](https://docs.astral.sh/uv/), Node.js, [Ollama](https://ollama.com/), and API keys for DeepSeek, DashScope and MinerU.

1. Create the config files and fill in your keys:

   ```bash
   cp agent-service/.env.example agent-service/.env
   cp deploy/milvus/user.yaml.example deploy/milvus/user.yaml
   ```

   `agent-service/.env` needs `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY` and `MINERU_TOKEN`. `deploy/milvus/user.yaml` needs the DashScope key, which Milvus uses for reranking.

2. Start PostgreSQL and Milvus. On first start, PostgreSQL creates the tables and loads the product catalog.

   ```bash
   docker compose -f deploy/docker-compose.yml up -d
   ```

3. Download the embedding model:

   ```bash
   ollama pull qwen3-embedding:0.6b
   ```

4. Install the Python dependencies and build the knowledge base (once). Put the policy PDFs in `agent-service/data/raw/kb` first, named as in the `clause_name` column of the `products` table.

   ```bash
   cd agent-service
   uv sync
   uv run python -m scripts.ingest_rag
   ```

5. Start the API on http://127.0.0.1:8001:

   ```bash
   uv run python -m app.main
   ```

6. In another terminal, start the frontend and open http://localhost:5173:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```
