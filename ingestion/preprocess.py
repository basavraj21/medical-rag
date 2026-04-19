import re

def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def preprocess_papers(papers: list) -> list:
    processed = []
    for paper in papers:
        full_text = f"{paper['title']}. {paper['abstract']}"
        cleaned = clean_text(full_text)
        chunks = chunk_text(cleaned, chunk_size=200, overlap=30)
        for i, chunk in enumerate(chunks):
            processed.append({
                "pmid": paper["pmid"],
                "title": paper["title"],
                "chunk_id": f"{paper['pmid']}_{i}",
                "text": chunk,
                "source": paper["source"],
            })
    print(f"Created {len(processed)} chunks from {len(papers)} papers")
    return processed


if __name__ == "__main__":
    from fetch_papers import run_ingestion
    papers = run_ingestion("type 2 diabetes metformin treatment", max_results=5)
    chunks = preprocess_papers(papers)
    for chunk in chunks[:3]:
        print("\n---")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Title: {chunk['title']}")
        print(f"Text: {chunk['text'][:200]}...")