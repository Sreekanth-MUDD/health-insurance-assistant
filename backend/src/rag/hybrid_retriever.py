"""
Hybrid Retriever Module with Integrated Reranker.

Combines Sparse Keyword Search (BM25) and Dense Semantic Vector Search (SentenceTransformers)
via Reciprocal Rank Fusion (RRF), followed by Cross-Encoder Reranking to return Top-K records.
"""

import re
from typing import List, Dict, Any, Tuple, Optional
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from backend.src.models.schemas import DocumentChunk
from backend.src.rag.reranker import Reranker

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
except Exception:
    SENTENCE_TRANSFORMER_AVAILABLE = False


def tokenize(text: str) -> List[str]:
    return re.findall(r'\w+', text.lower())


class HybridRetriever:
    def __init__(self, chunks: List[DocumentChunk], encoder=None, reranker=None):
        self.chunks = chunks
        self.corpus = [c.content for c in chunks]
        self.tokenized_corpus = [tokenize(c) for c in self.corpus]
        
        # 1. Keyword Search Engine (BM25)
        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        else:
            self.bm25 = None
        
        # 2. Dense Semantic Vector Engine — accept pre-loaded encoder
        self.encoder = encoder
        self.dense_embeddings = None
        self.vectorizer = None
        self.tfidf_matrix = None

        if self.encoder is None and SENTENCE_TRANSFORMER_AVAILABLE and self.corpus:
            try:
                self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                print(f"Fallback to TF-IDF dense vector space: {e}")
                self.encoder = None

        if self.encoder is not None and self.corpus:
            try:
                self.dense_embeddings = self.encoder.encode(self.corpus, show_progress_bar=False)
            except Exception as e:
                print(f"Encoding error, fallback to TF-IDF: {e}")
                self.encoder = None

        if self.encoder is None and self.corpus:
            self.vectorizer = TfidfVectorizer(stop_words='english')
            self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

        # 3. Post-Retrieval Reranker — accept pre-loaded reranker
        self.reranker = reranker if reranker is not None else Reranker()

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type_filter: Optional[str] = None,
        candidate_k: int = 5,
        rrf_k: int = 60,
        enable_reranker: bool = True
    ) -> List[Tuple[DocumentChunk, float]]:
        if not self.chunks or not self.corpus:
            return []

        # Keyword BM25 Ranking
        query_tokens = tokenize(query)
        if self.bm25 is not None:
            bm25_scores = self.bm25.get_scores(query_tokens)
        else:
            bm25_scores = [0.0] * len(self.chunks)
        bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)

        # Dense Semantic Vector Ranking
        if self.encoder is not None and self.dense_embeddings is not None:
            q_emb = self.encoder.encode([query])
            dense_sims = cosine_similarity(q_emb, self.dense_embeddings)[0]
        elif self.tfidf_matrix is not None:
            q_vec = self.vectorizer.transform([query])
            dense_sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        else:
            dense_sims = [0.0] * len(self.chunks)

        dense_ranked = sorted(enumerate(dense_sims), key=lambda x: x[1], reverse=True)

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[int, float] = {}
        for rank, (idx, score) in enumerate(bm25_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))
            
        for rank, (idx, score) in enumerate(dense_ranked):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        # Filter candidates by doc_type if requested
        sorted_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
        candidates: List[Tuple[DocumentChunk, float]] = []
        for idx in sorted_indices:
            chunk = self.chunks[idx]
            if doc_type_filter and chunk.doc_type != doc_type_filter:
                continue
            candidates.append((chunk, rrf_scores[idx]))
            if len(candidates) >= candidate_k:
                break

        # Apply Cross-Encoder Reranking if enabled
        if enable_reranker:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        
        return candidates[:top_k]
