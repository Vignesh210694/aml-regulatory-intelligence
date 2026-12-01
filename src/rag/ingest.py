import os
import shutil
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma, FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

REG_DIR = "data/policies/regulatory"
SOP_DIR = "data/policies/sop"
FAISS_INDEX_DIR = "data/vector_stores/faiss_regulatory"
CHROMA_PERSIST_DIR = "data/vector_stores/chroma_sop"
EMBED_MODEL = "nomic-embed-text:latest"


def load_and_chunk(directory: str, policy_type: str) -> list:
    loader = DirectoryLoader(
        directory,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    raw_docs = loader.load()
    if not raw_docs:
        raise FileNotFoundError(f"No markdown files found in {directory}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n- ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(raw_docs)

    for idx, doc in enumerate(chunks):
        source_name = Path(doc.metadata.get("source", "unknown.md")).name
        doc.metadata["policy_type"] = policy_type
        doc.metadata["source_file"] = source_name
        doc.metadata["chunk_id"] = f"{policy_type}_{source_name}_{idx}"

    return chunks


def build_vector_stores() -> None:
    os.makedirs("data/vector_stores", exist_ok=True)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # 1. Index External Regulatory Policies into FAISS
    print(f"Loading regulatory policies from {REG_DIR}...")
    reg_chunks = load_and_chunk(REG_DIR, policy_type="REGULATORY")
    faiss_store = FAISS.from_documents(reg_chunks, embeddings)
    faiss_store.save_local(FAISS_INDEX_DIR)
    print(f"Indexed {len(reg_chunks)} regulatory chunks into FAISS at '{FAISS_INDEX_DIR}'.")

    # 2. Index Internal SOPs into ChromaDB
    print(f"Loading internal SOPs from {SOP_DIR}...")
    sop_chunks = load_and_chunk(SOP_DIR, policy_type="INTERNAL_SOP")
    if os.path.exists(CHROMA_PERSIST_DIR):
        shutil.rmtree(CHROMA_PERSIST_DIR)

    chroma_store = Chroma.from_documents(
        documents=sop_chunks,
        embedding=embeddings,
        collection_name="aml_internal_sops",
        persist_directory=CHROMA_PERSIST_DIR,
    )
    print(f"Indexed {len(sop_chunks)} SOP chunks into ChromaDB at '{CHROMA_PERSIST_DIR}'.")


if __name__ == "__main__":
    build_vector_stores()