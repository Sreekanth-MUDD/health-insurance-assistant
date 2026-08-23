"""
Reranker Module for Health Insurance Policy & Clinical Document Retrieval.

Evaluates top hybrid retrieval candidate chunks using Cross-Encoder scoring
(or dense cross-similarity fallback) to select top-K highest relevance records.
"""

from typing import List, Tuple
from backend.src.models.schemas import DocumentChunk

try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except Exception:
    CROSS_ENCODER_AVAILABLE = False


class Reranker:
    """
    Reranks candidate document chunks retrieved by Hybrid Search (BM25 + Dense Vectors)
    using a dedicated Cross-Encoder attention model.
    """
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None
        if CROSS_ENCODER_AVAILABLE:
            try:
                self.model = CrossEncoder(model_name)
            except Exception as e:
                print(f"Reranker model loading fallback: {e}")
                self.model = None

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[DocumentChunk, float]],
        top_k: int = 5
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Reranks a list of (DocumentChunk, initial_score) tuples using Cross-Encoder scoring.
        Returns top_k (DocumentChunk, rerank_score) tuples.
        """
        if not candidates:
            return []

        # If Cross-Encoder model is available, compute pair scores
        if self.model is not None:
            try:
                import math
                pairs = [[query, chunk.content] for chunk, _ in candidates]
                scores = self.model.predict(pairs)
                
                scored_candidates = []
                for (chunk, initial_score), score in zip(candidates, scores):
                    # Apply sigmoid function to convert raw Cross-Encoder logit to 0.0 - 1.0 probability score
                    logit = float(score)
                    sigmoid_score = 1.0 / (1.0 + math.exp(-logit))
                    scored_candidates.append((chunk, round(sigmoid_score, 4)))
                
                scored_candidates.sort(key=lambda x: x[1], reverse=True)
                return scored_candidates[:top_k]
            except Exception as e:
                print(f"Error during CrossEncoder prediction: {e}")

        # Fallback: normalize initial RRF scores to 0.0 - 1.0 range
        if candidates:
            max_rrf = max(score for _, score in candidates) or 1.0
            candidates_norm = [(chunk, round(score / max_rrf, 4)) for chunk, score in candidates]
            candidates_norm.sort(key=lambda x: x[1], reverse=True)
            return candidates_norm[:top_k]

        return candidates[:top_k]
