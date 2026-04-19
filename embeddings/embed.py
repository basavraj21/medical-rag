from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None

def get_model():
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully")
    return _model


def embed_texts(texts: list) -> list:
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings.tolist()


def embed_chunks(chunks: list) -> list:
    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector
    return chunks


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))
    from fetch_papers import run_ingestion
    from preprocess import preprocess_papers

    papers = run_ingestion("type 2 diabetes metformin treatment", max_results=3)
    chunks = preprocess_papers(papers)
    chunks_with_embeddings = embed_chunks(chunks)
    
    print(f"\nTotal chunks with embeddings: {len(chunks_with_embeddings)}")
    print(f"Embedding size: {len(chunks_with_embeddings[0]['embedding'])} numbers")
    print(f"First 5 numbers of first embedding: {chunks_with_embeddings[0]['embedding'][:5]}")