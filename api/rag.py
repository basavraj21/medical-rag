import sys
import os

from dotenv import load_dotenv

import ollama
from ollama import Client

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ollama_client = Client(host=OLLAMA_HOST)

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "embeddings"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))

from embed import embed_texts
from vectorstore import search_similar

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
TOP_K = int(os.getenv("TOP_K_RESULTS", "5"))


def build_prompt(question: str, context_chunks: list) -> str:
    context_text = ""
    for i, chunk in enumerate(context_chunks):
        context_text += f"\n[Source {i+1}] Paper: {chunk['metadata']['title']}\n"
        context_text += f"PMID: {chunk['metadata']['pmid']}\n"
        context_text += f"Excerpt: {chunk['text']}\n"
    
    prompt = f"""You are a medical research assistant. Answer the question below using ONLY the information from the provided research paper excerpts. 

If the excerpts do not contain enough information to answer the question, say "The available research does not provide enough information to answer this question."

Always cite your sources using [Source N] notation when making a claim.

RESEARCH EXCERPTS:
{context_text}

QUESTION: {question}

ANSWER:"""
    return prompt


def answer_question(question: str) -> dict:
    print(f"\nQuestion: {question}")
    print("Step 1: Converting question to embedding...")
    query_embedding = embed_texts([question])[0]
    
    print(f"Step 2: Searching database for top {TOP_K} relevant chunks...")
    relevant_chunks = search_similar(query_embedding, top_k=TOP_K)
    
    if not relevant_chunks:
        return {
            "answer": "No relevant research papers found in the database.",
            "sources": [],
        }
    
    print("Step 3: Building prompt for the AI...")
    prompt = build_prompt(question, relevant_chunks)
    
    print(f"Step 4: Asking Mistral (via Ollama) for an answer...")
    response = ollama_client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer_text = response["message"]["content"]
    
    sources = [
        {
            "source_number": i + 1,
            "pmid": chunk["metadata"]["pmid"],
            "title": chunk["metadata"]["title"],
        }
        for i, chunk in enumerate(relevant_chunks)
    ]
    
    return {
        "answer": answer_text,
        "sources": sources,
    }


if __name__ == "__main__":
    question = "What are the main side effects of metformin in diabetes treatment?"
    result = answer_question(question)
    
    print("\n" + "=" * 60)
    print("FINAL ANSWER:")
    print("=" * 60)
    print(result["answer"])
    print("\n" + "=" * 60)
    print("SOURCES:")
    print("=" * 60)
    for source in result["sources"]:
        print(f"[Source {source['source_number']}] PMID: {source['pmid']}")
        print(f"  Title: {source['title']}\n")