# Agentic RAG

Production-oriented Agentic RAG service built with FastAPI, LangGraph, LlamaIndex, PostgreSQL, Redis, and configurable FAISS/Pinecone vector storage.

The workflow is explicitly modeled as:

`Plan -> Retrieve -> Reason -> Verify -> Act -> Respond`

## What is included

- Graph-based orchestration with bounded retries and no unbounded loops
- Advanced retrieval with query rewriting, hybrid retrieval, top-k recall, re-ranking, and context compression
- Strict JSON-schema tool layer
- Short-term memory in Redis and long-term memory in PostgreSQL
- Verification layer for grounding, hallucination risk, and confidence scoring
- Structured observability for trace steps, retrieved chunks, tool calls, latency, and token usage
- FastAPI endpoints for `/query`, `/ingest`, and `/health`
- Local FAISS default with Pinecone support
- Streaming endpoint behavior through SSE when `stream=true`

## Project structure

```text
agentic-rag/
├── app/
│   ├── agent/              # LangGraph state, prompts, workflow
│   ├── api/routes/         # FastAPI endpoints
│   ├── core/               # config, logging, dependencies, utilities
│   ├── db/                 # SQLAlchemy models, sessions, repositories
│   ├── evaluation/         # grounding + confidence checks
│   ├── llm/                # pluggable LLM providers
│   ├── memory/             # Redis session memory + long-term memory service
│   ├── observability/      # trace and usage helpers
│   ├── retrieval/          # ingestion, vector store, hybrid retrieval
│   ├── schemas/            # API and structured-output contracts
│   ├── services/           # runtime wiring
│   └── tools/              # calculator, DB query, external API mock
├── data/sample_docs/       # seed knowledge base
├── tests/                  # focused unit tests
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Architecture

### 1. Orchestrator

- Implemented with LangGraph in [app/agent/workflow.py](/Users/krishnadevss/Documents/agentic-rag/app/agent/workflow.py)
- Nodes:
  - `classify_intent`
  - `plan`
  - `retrieve`
  - `reason`
  - `act`
  - `verify`
  - `respond`
- Bounded by:
  - `MAX_REASONING_STEPS`
  - `MAX_RETRIEVAL_RETRIES`

### 2. Retrieval Layer

- Implemented in [app/retrieval/pipeline.py](/Users/krishnadevss/Documents/agentic-rag/app/retrieval/pipeline.py)
- Features:
  - query rewriting with structured LLM output
  - hybrid retrieval using vector search + BM25 keyword search
  - reciprocal-rank fusion
  - top-k retrieval with `RETRIEVAL_TOP_K`
  - re-ranking to top 5 with `SentenceTransformerRerank`
  - context compression by query-aware sentence selection
  - configurable chunking in [app/retrieval/vector_store.py](/Users/krishnadevss/Documents/agentic-rag/app/retrieval/vector_store.py)

### 3. Tool Layer

- Calculator tool
- Structured database query tool
- External API mock tool
- All tool calls are validated with strict Pydantic schemas in [app/schemas/llm.py](/Users/krishnadevss/Documents/agentic-rag/app/schemas/llm.py)

### 4. Memory

- Session memory and response cache in Redis
- Long-term memory persisted in PostgreSQL
- Past interactions are injected into planning and retrieval rewriting

### 5. Evaluation and Guardrails

- Implemented in [app/evaluation/service.py](/Users/krishnadevss/Documents/agentic-rag/app/evaluation/service.py)
- Checks:
  - grounding
  - hallucination risk
  - confidence score
  - recommended action
- Low-confidence responses can trigger retrieval retry or clarification

## Environment setup

### Option A: local Python 3.11+

1. Create a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

3. Copy the example env file:

```bash
cp .env.example .env
```

4. Start PostgreSQL and Redis.

### Option B: Docker Compose

1. Copy env:

```bash
cp .env.example .env
```

2. Set `OPENAI_API_KEY` in `.env` for OpenAI mode.

3. Start the stack:

```bash
docker compose up --build
```

## Configuration notes

- Default LLM mode is `openai`
- For a local no-key demo path:
  - set `LLM_PROVIDER=mock`
  - set `EMBEDDING_PROVIDER=local`
- Default vector store is `faiss`
- To use Pinecone:
  - set `VECTOR_STORE_BACKEND=pinecone`
  - set `PINECONE_API_KEY`
  - optionally override `PINECONE_INDEX_NAME` and `PINECONE_NAMESPACE`

## Running locally

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The service bootstraps:

- database schema creation
- sample order data
- optional ingestion of files in `data/sample_docs`

## API endpoints

### `POST /query`

Request body:

```json
{
  "query": "What is the enterprise P1 response target?",
  "session_id": "demo-session-1",
  "stream": false,
  "metadata": {
    "source": "local-demo"
  }
}
```

Streaming mode:

```json
{
  "query": "Check order ORD-1002 and summarize the shipping status.",
  "session_id": "ops-session-1",
  "stream": true
}
```

### `POST /ingest`

Multipart upload of one or more documents.

Example:

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@data/sample_docs/company_handbook.md" \
  -F "files=@data/sample_docs/pricing_catalog.md"
```

### `GET /health`

Returns component status for PostgreSQL, Redis, LLM provider, and vector store configuration.

## Example queries

- `What is the escalation path for a P1 incident?`
- `Compare the Growth and Enterprise support response targets.`
- `What is the annual price for 17 Growth seats with the 10 percent prepay discount?`
- `Check order ORD-1002 and tell me the tracking ID.`
- `What are the conditions for resolving a P1 incident?`

## Sample dataset

Included in [data/sample_docs/company_handbook.md](/Users/krishnadevss/Documents/agentic-rag/data/sample_docs/company_handbook.md), [data/sample_docs/pricing_catalog.md](/Users/krishnadevss/Documents/agentic-rag/data/sample_docs/pricing_catalog.md), and [data/sample_docs/incident_playbook.md](/Users/krishnadevss/Documents/agentic-rag/data/sample_docs/incident_playbook.md).

Seed PostgreSQL operational data includes:

- `customer_orders`
- `memory_records`
- `document_records`
- `query_runs`

## Observability

Each query response includes:

- step trace
- tool calls
- citations
- confidence
- latency
- token usage summary

The trace payload is also persisted to PostgreSQL in `query_runs`.

## Validation

Compile-only validation performed in this workspace:

```bash
python3 -m py_compile $(rg --files -g '*.py' app tests)
```

Full runtime validation still requires:

- Python 3.11+
- installed dependencies
- PostgreSQL
- Redis
- OpenAI API key for `openai` mode, or mock/local fallback configuration

## Production scaling suggestions

- Move FAISS to Pinecone or another managed vector store for multi-node deployments.
- Replace heuristic memory search with semantic memory retrieval over a dedicated memory index.
- Add OpenTelemetry export for traces and metrics.
- Push LangGraph events into a message bus for replay and auditability.
- Add auth, tenant isolation, and per-tenant namespaces for vector and memory storage.
- Put Redis behind a managed deployment with persistence and eviction policy tuning.
- Add background ingestion workers for large documents and PDFs.
- Add offline evaluation suites for answer quality, retrieval quality, and tool-routing accuracy.
- Add circuit breakers and rate limiting around external providers.
