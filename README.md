# Medical Literature Q&A Engine

A production-grade Retrieval Augmented Generation (RAG) pipeline that answers clinical questions using real research papers from PubMed. Built with Python, FastAPI, ChromaDB, and a locally-hosted Mistral LLM via Ollama. Fully containerised with Docker.

## Why this project

Healthcare AI systems need to be accurate, citable, and privacy-preserving. A general-purpose LLM cannot be trusted with clinical questions — it hallucinates medical facts. This project solves that by grounding every answer in real peer-reviewed research, with traceable citations back to PubMed IDs.

## What it does

1. Fetches medical research papers from the PubMed API based on a search query
2. Cleans and chunks the papers into semantically meaningful passages
3. Generates vector embeddings using sentence-transformers
4. Stores embeddings in ChromaDB for fast semantic retrieval
5. When a user asks a question, retrieves the most relevant chunks via similarity search
6. Passes the retrieved context to a local Mistral LLM (via Ollama) to generate a grounded, cited answer
7. Exposes everything through a FastAPI web service with interactive documentation

## Architecture

```
User question
     │
     ▼
FastAPI endpoint  ──▶  Sentence-Transformer embedding
                                    │
                                    ▼
                            ChromaDB similarity search
                                    │
                                    ▼
                     Top-K relevant paper chunks
                                    │
                                    ▼
                       Mistral LLM (via Ollama)
                                    │
                                    ▼
                    Cited answer with PMIDs
```

## Tech stack

- **Python 3.11** — core language
- **FastAPI** — REST API layer
- **ChromaDB** — vector database for semantic search
- **sentence-transformers** — embedding model (all-MiniLM-L6-v2)
- **Ollama + Mistral 7B** — local LLM for answer generation
- **Docker Compose** — service orchestration
- **PubMed E-utilities API** — data source

## Getting started

### Prerequisites

- Docker Desktop installed and running
- Ollama installed locally with Mistral pulled (`ollama pull mistral`)

### Run the project

```bash
git clone https://github.com/YOUR_USERNAME/medical-rag.git
cd medical-rag
cp .env.example .env
docker compose up --build
```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

## API endpoints

| Method | Endpoint  | Description                                        |
| ------ | --------- | -------------------------------------------------- |
| GET    | `/`       | Service status and available endpoints             |
| GET    | `/stats`  | Number of documents in the database                |
| POST   | `/ingest` | Fetch and index PubMed papers for a given query    |
| POST   | `/ask`    | Ask a clinical question and receive a cited answer |

### Example: ingesting papers

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"query": "type 2 diabetes metformin treatment", "max_results": 20}'
```

### Example: asking a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the side effects of metformin for diabetes patients?"}'
```

### Sample response

```json
{
  "answer": "The available research suggests that the most common side effects of metformin are gastrointestinal in nature [Source 5]. However, it also carries a rare but serious risk of lactic acidosis...",
  "sources": [
    {
      "source_number": 1,
      "pmid": "41987548",
      "title": "Which place for metformin in the management of type 2 diabetes?"
    }
  ]
}
```

## Project structure

```
medical-rag/
├── ingestion/
│   ├── fetch_papers.py       # PubMed API client
│   └── preprocess.py         # Text cleaning and chunking
├── embeddings/
│   ├── embed.py              # Sentence-transformer embedding logic
│   └── vectorstore.py        # ChromaDB wrapper
├── api/
│   ├── main.py               # FastAPI application
│   └── rag.py                # RAG orchestration and LLM calls
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

## Key design decisions

- **Local LLM via Ollama** — keeps patient data private and removes per-token cost concerns, critical for healthcare use cases
- **ChromaDB over cloud vector DBs** — simple, persistent, and runs in the same compose stack
- **Chunking with overlap** — 200-word chunks with 30-word overlap preserves context across chunk boundaries
- **Citation enforcement in prompt** — the LLM is explicitly instructed to cite sources and refuse to answer when evidence is insufficient, reducing hallucination risk

## What I learned

- Building end-to-end ETL pipelines for unstructured text data
- Designing RAG architectures with retrieval, context assembly, and generation stages
- Deploying multi-service Python applications with Docker Compose
- Working with healthcare data APIs and understanding PubMed's structure

## Future improvements

- Add hybrid search (BM25 + dense embeddings) for better keyword coverage
- Implement re-ranking with a cross-encoder model
- Add evaluation metrics (retrieval precision, answer faithfulness)
- Support PDF ingestion for full-text papers beyond abstracts
- Add authentication and per-user databases for multi-tenant deployments

## License

MIT

## Author

Built as a portfolio project demonstrating end-to-end ML engineering skills — ETL, embeddings, vector search, LLM integration, and containerised deployment.
