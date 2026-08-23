import os
from backend.src.config import settings
from backend.src.rag.chunker import DocumentChunker
from backend.src.rag.pgvector_store import PgVectorStore
from sentence_transformers import SentenceTransformer

def init_local_pgvector_db():
    print(f"Connecting to local PostgreSQL database at: {settings.postgres_connection_string}")
    store = PgVectorStore(connection_string=settings.postgres_connection_string)
    
    # 1. Initialize Extension & Schema
    store.init_db()

    # 2. Load Chunks
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
    chunker = DocumentChunker(data_dir=data_dir)
    chunks = chunker.load_and_chunk_all()
    print(f"Loaded {len(chunks)} semantic chunks for ingestion.")

    # 3. Generate Embeddings using HuggingFace SentenceTransformers (no OpenAI needed!)
    print(f"Generating embeddings using model: {settings.EMBEDDING_MODEL_NAME}...")
    encoder = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
    texts = [c.content for c in chunks]
    embeddings = encoder.encode(texts, show_progress_bar=True).tolist()

    # 4. Ingest into pgvector
    store.insert_chunks(chunks, embeddings)
    print("Successfully ingested all document chunks into local PostgreSQL pgvector!")

if __name__ == "__main__":
    init_local_pgvector_db()
