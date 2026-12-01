import os
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import re

PDF_PATH = "./loan_policy_2.pdf"

PERSIST_DIR = "./chroma_db"

def extract_section(text: str) -> str:
    """Find the first section-number pattern like '2.2' in a chunk's text."""
    match = re.search(r'\b\d\.\d\b', text)
    return match.group() if match else "unknown"

def build_store():

    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()

        # ── Split ──
        # RecursiveCharacterTextSplitter breaks each page into smaller chunks.
        # chunk_size=500: max characters per chunk — small enough to keep
        #   retrieved context focused (see L1: dilution problem), big enough
        #   to hold a full sentence or two of policy text.
        # chunk_overlap=50: each chunk repeats ~50 chars from the end of the
        #   previous one, so a sentence that straddles a chunk boundary
        #   doesn't get cut in a way that loses its meaning entirely.

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    

        # ── Stable IDs (this is the production-grade fix for the duplication
        # bug you hit in L3) ──
        # Instead of vectorstore.from_documents() — which blindly INSERTS every
        # time, causing duplicates on re-run — we give each chunk an explicit ID.
        # add_documents(ids=...) is an UPSERT: if a chunk with that ID already
        # exists, Chroma overwrites it in place instead of adding a new copy.
        #
        # CAVEAT (the thing to think about before trusting this scheme):
        # these IDs are just "chunk_0, chunk_1, ..." based on POSITION in the
        # current split. If the PDF changes and re-splitting produces different
        # chunk boundaries, chunk_5 today might not correspond to the same text
        # as chunk_5 after re-ingesting an edited PDF. This ID scheme is stable
        # WITHIN one version of the document, not stable ACROSS document edits.
        # A more robust scheme (not needed yet, but worth knowing) would hash
        # the chunk's actual content into the ID, so identical text always maps
        # to the same ID regardless of position.
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    
    for chunk in chunks:
        chunk.metadata["section"] = extract_section(chunk.page_content)
    # ── Embed + store ──
        # Same local, free, fixed-384-dim model from L2. Loaded once here,
        # NOT per-request — loading model weights is the expensive part.
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # collection_name lets multiple logical document sets live in the same
        # persist_directory without colliding (e.g. "loan_policy" vs future
        # "kyc_policy") — not strictly needed yet with one PDF, but it's the
        # correct habit for when there's more than one document type later.

    vectorstore = Chroma(
        collection_name="loan_policy",
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR
    )

    vectorstore.add_documents(documents=chunks, ids=ids)

    print(f"Ingested {len(chunks)} chunks with stable ids into {PERSIST_DIR}")
    return vectorstore

if __name__ == "__main__":
    build_store()


