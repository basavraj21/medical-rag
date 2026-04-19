import chromadb
import os
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION_NAME = "medical_papers"

_client = None
_collection = None

def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_collection():
    global _collection
    if _collection is None:
        client = get_client()
        _collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def store_chunks(chunks_with_embeddings: list):
    collection = get_collection()
    
    ids = [chunk["chunk_id"] for chunk in chunks_with_embeddings]
    embeddings = [chunk["embedding"] for chunk in chunks_with_embeddings]
    documents = [chunk["text"] for chunk in chunks_with_embeddings]
    metadatas = [
        {
            "pmid": chunk["pmid"],
            "title": chunk["title"],
            "source": chunk["source"],
        }
        for chunk in chunks_with_embeddings
    ]
    
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    print(f"Stored {len(chunks_with_embeddings)} chunks in ChromaDB")


def search_similar(query_embedding: list, top_k: int = 5) -> list:
    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )
    
    matches = []
    for i in range(len(results["ids"][0])):
        matches.append({
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })
    return matches


def count_documents() -> int:
    collection = get_collection()
    return collection.count()


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))
    from fetch_papers import run_ingestion
    from preprocess import preprocess_papers
    from embed import embed_chunks, embed_texts

    papers = run_ingestion("type 2 diabetes metformin treatment", max_results=5)
    chunks = preprocess_papers(papers)
    chunks_with_embeddings = embed_chunks(chunks)
    store_chunks(chunks_with_embeddings)
    
    print(f"\nTotal documents in database: {count_documents()}")
    
    query = "What are the side effects of metformin?"
    print(f"\nSearching for: '{query}'")
    query_embedding = embed_texts([query])[0]
    results = search_similar(query_embedding, top_k=3)
    
    for i, match in enumerate(results):
        print(f"\n--- Match {i+1} (distance: {match['distance']:.3f}) ---")
        print(f"Title: {match['metadata']['title']}")
        print(f"Text: {match['text'][:200]}...")