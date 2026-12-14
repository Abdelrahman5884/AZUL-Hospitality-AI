# Hotel Chatbot AI Service

Python AI/RAG service for a hotel customer-service chatbot. This repository contains only the FastAPI AI service. It does not include Laravel/backend code, booking tools, PMS integrations, Meta integrations, production authentication, or relational databases.

## Architecture

The service is structured around a simple RAG flow:

```text
User
↓
FastAPI AI Service
↓
Chatbot Service
↓
RAG Retrieval
↓
Qdrant
↓
Retrieved Knowledge
↓
LLM
↓
Response
```

FastAPI exposes the API. The chatbot service orchestrates retrieval and generation. Qdrant stores one shared hotel knowledge collection with vectors and payload metadata. Retrieval filters by `hotel_id` and `status=approved` so multiple hotels can share the same collection safely.

## Folder Structure

```text
hotel-chatbot-ai/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas/
│   │   ├── knowledge.py
│   │   └── chat.py
│   ├── rag/
│   │   ├── embeddings.py
│   │   ├── chunking.py
│   │   ├── qdrant.py
│   │   ├── ingestion.py
│   │   └── retrieval.py
│   ├── llm/
│   │   ├── client.py
│   │   └── prompts.py
│   └── services/
│       └── chatbot.py
├── data/
│   └── knowledge_base/
│       └── sample.json
├── tests/
│   ├── test_embeddings.py
│   ├── test_retrieval.py
│   └── test_chatbot.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── Dockerfile
└── README.md
```

## Environment Variables

Copy `.env.example` to `.env` and fill in real values when running against live services.

```env
OPENAI_API_KEY=
OPENAI_BASE_URL=
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small

QDRANT_URL=
QDRANT_API_KEY=
QDRANT_COLLECTION=hotel_knowledge_base

RAG_TOP_K=5
CHUNK_SIZE=900
CHUNK_OVERLAP=120
```

`OPENAI_BASE_URL` is optional and allows another OpenAI-compatible API later.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run FastAPI

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Chat endpoint:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"hotel_id":"hotel_001","message":"el breakfast included wala la2?"}'
```

## Qdrant

Qdrant stores knowledge chunks as vectors plus metadata payload. The service uses one collection, `hotel_knowledge_base`, unless `QDRANT_COLLECTION` overrides it. Each payload includes fields such as `hotel_id`, `status`, `category`, `language`, `question`, and `answer`.

Retrieval is designed to search only approved knowledge for the current hotel:

```text
hotel_id = current hotel
AND
status = approved
```

Do not create a separate collection per hotel unless there is a later, measured scaling reason.

## Embeddings

The embedding code uses an `EmbeddingProvider` abstraction so the provider and model can be replaced. The default implementation is prepared for OpenAI-compatible embeddings because it is straightforward to run and widely supported.

The model is configured with `EMBEDDING_MODEL`; it is not hardcoded into the retrieval or ingestion pipeline. The default placeholder is `text-embedding-3-small`, but this should be evaluated before production for Arabic, Egyptian Arabic, Franco Arabic, English, and mixed-language hotel queries. Production selection should be based on retrieval quality tests using real anonymized hotel questions and approved answers.

## Tests

Unit tests avoid live OpenAI and Qdrant credentials by using fakes:

```bash
pytest
```

## Current Limitations

- No live ingestion command or CLI yet.
- No production authentication.
- No booking, pricing, availability, PMS, or payment tools.
- No WhatsApp, Instagram, Facebook, or Meta integration.
- No final embedding model evaluation has been completed.
- No observability, tracing, or production deployment configuration beyond a basic Dockerfile.

## Future Steps

1. Add an ingestion command for `data/knowledge_base/*.json`.
2. Run embedding-model evaluation for Arabic, Egyptian Arabic, Franco Arabic, English, and mixed-language queries.
3. Add Qdrant collection indexing for payload fields used in filters.
4. Add integration tests with a local Qdrant container.
5. Add structured logging and request tracing.
6. Add production auth at the service boundary.
7. Add booking/PMS tools only after the core RAG answers are stable.
