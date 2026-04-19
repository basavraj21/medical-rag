import requests
import xml.etree.ElementTree as ET
import time
import os
from dotenv import load_dotenv

load_dotenv()

EMAIL = os.getenv("PUBMED_EMAIL")
BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

def search_pubmed(query: str, max_results: int = 50) -> list:
    url = f"{BASE_URL}/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "email": EMAIL,
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()
    ids = data["esearchresult"]["idlist"]
    print(f"Found {len(ids)} papers for query: '{query}'")
    return ids


def fetch_abstracts(pmids: list) -> list:
    if not pmids:
        return []
    url = f"{BASE_URL}/efetch.fcgi"
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        "email": EMAIL,
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    papers = []
    root = ET.fromstring(response.content)
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//PMID")
        title_el = article.find(".//ArticleTitle")
        abstract_el = article.find(".//AbstractText")
        if abstract_el is None or abstract_el.text is None:
            continue
        papers.append({
            "pmid": pmid_el.text if pmid_el is not None else "unknown",
            "title": title_el.text if title_el is not None else "No title",
            "abstract": abstract_el.text,
            "source": "PubMed",
        })
    print(f"Successfully fetched {len(papers)} abstracts")
    return papers


def run_ingestion(query: str, max_results: int = 50) -> list:
    pmids = search_pubmed(query, max_results)
    time.sleep(0.5)
    papers = fetch_abstracts(pmids)
    return papers


if __name__ == "__main__":
    results = run_ingestion("type 2 diabetes metformin treatment", max_results=10)
    for paper in results[:3]:
        print("\n---")
        print(f"PMID: {paper['pmid']}")
        print(f"Title: {paper['title']}")
        print(f"Abstract (first 200 chars): {paper['abstract'][:200]}...")
