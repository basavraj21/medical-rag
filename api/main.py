from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "embeddings"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))

from rag import answer_question
from vectorstore import count_documents
from fetch_papers import run_ingestion
from preprocess import preprocess_papers
from embed import embed_chunks
from vectorstore import store_chunks


app = FastAPI(
    title="Medical Literature Q&A Engine",
    description="Ask clinical questions answered from real PubMed research papers",
    version="1.0.0",
)


class QuestionRequest(BaseModel):
    question: str


class IngestRequest(BaseModel):
    query: str
    max_results: int = 20


@app.get("/")
def root():
    return {
        "service": "Medical Literature Q&A Engine",
        "status": "running",
        "documents_in_database": count_documents(),
        "endpoints": {
            "ask": "POST /ask",
            "ingest": "POST /ingest",
            "stats": "GET /stats",
        },
    }


@app.get("/stats")
def stats():
    return {
        "documents_in_database": count_documents(),
    }


@app.post("/ask")
def ask(request: QuestionRequest):
    if count_documents() == 0:
        raise HTTPException(
            status_code=400,
            detail="Database is empty. Please ingest papers first via POST /ingest",
        )
    try:
        result = answer_question(request.question)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest(request: IngestRequest):
    try:
        papers = run_ingestion(request.query, request.max_results)
        chunks = preprocess_papers(papers)
        chunks_with_embeddings = embed_chunks(chunks)
        store_chunks(chunks_with_embeddings)
        return {
            "status": "success",
            "query": request.query,
            "papers_fetched": len(papers),
            "chunks_created": len(chunks),
            "total_documents_in_database": count_documents(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))