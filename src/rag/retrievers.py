from typing import Dict, List

from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

# Must match the exact Ollama embedding model and paths used in src/rag/ingest.py
EMBEDDING_MODEL_NAME = "nomic-embed-text:latest"
OLLAMA_BASE_URL = "http://localhost:11434"
FAISS_REGULATORY_PATH = "data/vector_stores/faiss_regulatory"
CHROMA_SOP_PATH = "data/vector_stores/chroma_sop"


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        base_url=OLLAMA_BASE_URL,
    )


def retrieve_compliance_context(query: str, k: int = 3) -> Dict[str, List[str]]:
    """
    Queries both FAISS (regulatory policies) and ChromaDB (internal SOPs)
    and returns formatted text chunks for the compliance auditor agent.
    """
    embeddings = get_embeddings()

    # 1. Load FAISS regulatory index
    faiss_store = FAISS.load_local(
        FAISS_REGULATORY_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    reg_docs = faiss_store.similarity_search(query, k=k)
    regulatory_chunks = [
        f"\n{doc.page_content}"
        for doc in reg_docs
    ]

    # 2. Load ChromaDB internal SOP store
    chroma_store = Chroma(
        persist_directory=CHROMA_SOP_PATH,
        embedding_function=embeddings,
    )
    sop_docs = chroma_store.similarity_search(query, k=k)
    sop_chunks = [
        f"\n{doc.page_content}"
        for doc in sop_docs
    ]

    return {
        "regulatory_docs": regulatory_chunks,
        "sop_docs": sop_chunks,
    }


if __name__ == "__main__":
    sample_query = "Multiple cash deposits just under $10,000 followed by an offshore wire transfer."
    results = retrieve_compliance_context(sample_query, k=2)

    print("--- FAISS REGULATORY MATCHES ---")
    for chunk in results["regulatory_docs"]:
        print(chunk, "\n")

    print("--- CHROMA INTERNAL SOP MATCHES ---")
    for chunk in results["sop_docs"]:
        print(chunk, "\n")