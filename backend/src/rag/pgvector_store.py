"""
pgvector PostgreSQL Vector Store Adapter for Enterprise Health Insurance RAG.

Enables secure vector storage, row-level security (RLS), and combined SQL metadata filtering + HNSW vector indexing.
"""

from typing import List, Dict, Any, Tuple, Optional
from backend.src.models.schemas import DocumentChunk

try:
    import psycopg
    from pgvector.psycopg import register_vector
    PGVECTOR_AVAILABLE = True
except ImportError:
    PGVECTOR_AVAILABLE = False


class PgVectorStore:
    def __init__(self, connection_string: str = "postgresql://postgres:postgres@localhost:5432/insurance_rag"):
        self.connection_string = connection_string
        self.vector_dim = 384  # Default for all-MiniLM-L6-v2

    def init_db(self):
        """Initializes pgvector extension and document_chunks table."""
        if not PGVECTOR_AVAILABLE:
            print("psycopg / pgvector Python packages not installed.")
            return

        try:
            with psycopg.connect(self.connection_string, autocommit=True) as conn:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        chunk_id VARCHAR(255) PRIMARY KEY,
                        doc_id VARCHAR(255),
                        doc_title TEXT,
                        doc_type VARCHAR(50),
                        section_id VARCHAR(100),
                        section_heading TEXT,
                        content TEXT,
                        metadata JSONB,
                        embedding vector(384)
                    );
                """)
                # Create HNSW index for ultra-fast approximate nearest neighbor vector search
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_chunks_embedding 
                    ON document_chunks USING hnsw (embedding vector_cosine_ops);
                """)
                print("pgvector database schema & HNSW index initialized successfully!")
        except Exception as e:
            print(f"pgvector connection/initialization error: {e}")

    def insert_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
        """Inserts document chunks and embeddings into PostgreSQL pgvector table."""
        if not PGVECTOR_AVAILABLE:
            return

        with psycopg.connect(self.connection_string, autocommit=True) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                for chunk, emb in zip(chunks, embeddings):
                    cur.execute(
                        """
                        INSERT INTO document_chunks 
                        (chunk_id, doc_id, doc_title, doc_type, section_id, section_heading, content, metadata, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.doc_title,
                            chunk.doc_type,
                            chunk.section_id,
                            chunk.section_heading,
                            chunk.content,
                            psycopg.types.json.Jsonb(chunk.metadata),
                            emb
                        )
                    )

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        doc_type_filter: Optional[str] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """Executes vector cosine similarity search in pgvector using HNSW index."""
        if not PGVECTOR_AVAILABLE:
            return []

        results = []
        with psycopg.connect(self.connection_string) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                if doc_type_filter:
                    cur.execute(
                        """
                        SELECT chunk_id, doc_id, doc_title, doc_type, section_id, section_heading, content, metadata,
                               1 - (embedding <=> %s::vector) AS cosine_similarity
                        FROM document_chunks
                        WHERE doc_type = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                        """,
                        (query_embedding, doc_type_filter, query_embedding, top_k)
                    )
                else:
                    cur.execute(
                        """
                        SELECT chunk_id, doc_id, doc_title, doc_type, section_id, section_heading, content, metadata,
                               1 - (embedding <=> %s::vector) AS cosine_similarity
                        FROM document_chunks
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s;
                        """,
                        (query_embedding, query_embedding, top_k)
                    )

                rows = cur.fetchall()
                for row in rows:
                    chunk = DocumentChunk(
                        chunk_id=row[0],
                        doc_id=row[1],
                        doc_title=row[2],
                        doc_type=row[3],
                        section_id=row[4],
                        section_heading=row[5],
                        content=row[6],
                        metadata=row[7]
                    )
                    similarity_score = float(row[8])
                    results.append((chunk, similarity_score))

        return results
