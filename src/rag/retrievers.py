from langchain_community.vectorstores import Chroma, FAISS
from langchain_ollama import OllamaEmbeddings

FAISS_INDEX_DIR = "data/vector_stores/faiss_regulatory"
CHROMA_PERSIST_DIR = "data/vector_stores/chroma_sop"
EMBED_MODEL = "nomic-embed-text:latest"


class AMLPolicyRetriever:
    def __init__(self) -> None:
        self.embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        self.faiss_store = FAISS.load_local(
            FAISS_INDEX_DIR,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.chroma_store = Chroma(
            collection_name="aml_internal_sops",
            embedding_function=self.embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    def query_regulations(self, query: str, k: int = 3) -> list[dict]:
        docs = self.faiss_store.similarity_search(query, k=k)
        return [
            {
                "source": d.metadata.get("source_file"),
                "policy_type": "REGULATORY",
                "content": d.page_content.strip(),
            }
            for d in docs
        ]

    def query_sops(self, query: str, k: int = 3) -> list[dict]:
        docs = self.chroma_store.similarity_search(query, k=k)
        return [
            {
                "source": d.metadata.get("source_file"),
                "policy_type": "INTERNAL_SOP",
                "content": d.page_content.strip(),
            }
            for d in docs
        ]

    def retrieve_combined_context(self, query: str, k_per_store: int = 2) -> dict:
        return {
            "regulatory_citations": self.query_regulations(query, k=k_per_store),
            "internal_sop_citations": self.query_sops(query, k=k_per_store),
        }


if __name__ == "__main__":
    retriever = AMLPolicyRetriever()
    sample_query = "Structuring transfers between 8800 and 9999 to Cayman Islands KY"
    results = retriever.retrieve_combined_context(sample_query, k_per_store=2)

    print("=== Regulatory Matches (FAISS) ===")
    for item in results["regulatory_citations"]:
        print(f"[{item['source']}] {item['content'][:160]}...\n")

    print("=== Internal SOP Matches (ChromaDB) ===")
    for item in results["internal_sop_citations"]:
        print(f"[{item['source']}] {item['content'][:160]}...\n")