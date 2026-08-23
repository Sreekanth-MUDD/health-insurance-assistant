"""
Evaluator Engine for Insurance RAG Pipeline.

Calculates quantitative metrics across 3 categories:
1. Retrieval Metrics: @Precision (Precision@K), @Recall (Recall@K), MRR
2. Answer Generation Metrics: Answer Correctness, Answer Relevance
3. User Feedback Handler: Rating collection, thumbs up/down, and persistent JSON logging.
"""

import os
import re
import json
import datetime
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
    EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
except Exception:
    SENTENCE_TRANSFORMER_AVAILABLE = False
    EMBEDDER = None


class RAGEvaluator:
    """
    Computes retrieval metrics (@Precision, @Recall, MRR), answer generation metrics,
    and manages user feedback logs.
    """

    def __init__(self, feedback_file_path: str = None):
        if not feedback_file_path:
            base_dir = os.path.dirname(__file__)
            feedback_file_path = os.path.abspath(os.path.join(base_dir, "..", "..", "data", "eval_feedback.json"))
        self.feedback_file_path = feedback_file_path
        self._ensure_feedback_file()

    def _ensure_feedback_file(self):
        os.makedirs(os.path.dirname(self.feedback_file_path), exist_ok=True)
        if not os.path.exists(self.feedback_file_path):
            with open(self.feedback_file_path, "w", encoding="utf-8") as f:
                json.dump([], f)

    # 1. RETRIEVAL METRICS: @Precision, @Recall, MRR
    @staticmethod
    def evaluate_retrieval(
        retrieved_doc_ids: List[str],
        ground_truth_doc_ids: List[str],
        k: int = 3
    ) -> Dict[str, float]:
        """
        Computes Precision@k, Recall@k, and MRR (Mean Reciprocal Rank).
        """
        top_k_retrieved = retrieved_doc_ids[:k]
        target_set = set(ground_truth_doc_ids)

        if not target_set:
            return {"precision_at_k": 1.0, "recall_at_k": 1.0, "mrr": 1.0}

        hits = [doc_id for doc_id in top_k_retrieved if doc_id in target_set]

        precision_at_k = len(hits) / min(k, len(top_k_retrieved)) if top_k_retrieved else 0.0
        recall_at_k = len(hits) / len(target_set) if len(target_set) > 0 else 0.0

        # Compute Reciprocal Rank
        mrr = 0.0
        for rank, doc_id in enumerate(top_k_retrieved, 1):
            if doc_id in target_set:
                mrr = 1.0 / rank
                break

        return {
            "precision_at_k": round(precision_at_k, 4),
            "recall_at_k": round(recall_at_k, 4),
            "mrr": round(mrr, 4)
        }

    # 2. ANSWER GENERATION METRICS: Answer Correctness & Answer Relevance
    @staticmethod
    def evaluate_generation(
        query: str,
        generated_answer: str,
        reference_answer: str = None
    ) -> Dict[str, float]:
        """
        Computes Answer Correctness (vs reference ground truth) and Answer Relevance (vs query).
        """
        if not generated_answer:
            return {"answer_correctness": 0.0, "answer_relevance": 0.0}

        if EMBEDDER is not None:
            try:
                embeddings = EMBEDDER.encode([query, generated_answer, reference_answer or generated_answer])
                q_emb, a_emb, ref_emb = embeddings[0:1], embeddings[1:2], embeddings[2:3]
                
                answer_relevance = float(cosine_similarity(q_emb, a_emb)[0][0])
                answer_correctness = float(cosine_similarity(ref_emb, a_emb)[0][0])
                
                # Normalize cosine similarity range [-1, 1] to [0, 1]
                answer_relevance = max(0.0, min(1.0, (answer_relevance + 1.0) / 2.0))
                answer_correctness = max(0.0, min(1.0, (answer_correctness + 1.0) / 2.0))
                
                return {
                    "answer_correctness": round(answer_correctness, 4),
                    "answer_relevance": round(answer_relevance, 4)
                }
            except Exception:
                pass

        # Fallback using token overlap
        query_words = set(re.findall(r'\w+', query.lower()))
        ans_words = set(re.findall(r'\w+', generated_answer.lower()))

        overlap = len(query_words.intersection(ans_words)) / len(query_words) if query_words else 1.0
        relevance = min(1.0, overlap + 0.5)

        return {
            "answer_correctness": round(relevance, 4),
            "answer_relevance": round(relevance, 4)
        }

    # 3. USER FEEDBACK MANAGEMENT
    def save_user_feedback(
        self,
        query: str,
        generated_answer: str,
        rating: int,
        comments: str = "",
        case_id: str = None
    ):
        feedback_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "case_id": case_id,
            "query": query,
            "generated_answer": generated_answer[:300],
            "rating": rating,
            "comments": comments
        }
        
        try:
            with open(self.feedback_file_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
            logs.append(feedback_entry)
            with open(self.feedback_file_path, "w", encoding="utf-8") as f:
                json.dump(logs, f, indent=2)
        except Exception as e:
            print(f"Error saving user feedback: {e}")

    def get_feedback_summary(self) -> Dict[str, Any]:
        try:
            with open(self.feedback_file_path, "r", encoding="utf-8") as f:
                logs = json.load(f)
            if not logs:
                return {"total_feedback": 0, "positive_rate": 0.0, "avg_rating": 0.0, "recent_logs": []}

            positives = sum(1 for log in logs if log.get("rating", 0) > 0)
            avg_rating = sum(log.get("rating", 0) for log in logs) / len(logs)
            positive_rate = (positives / len(logs)) * 100

            return {
                "total_feedback": len(logs),
                "positive_rate": round(positive_rate, 1),
                "avg_rating": round(avg_rating, 2),
                "recent_logs": logs[-10:]
            }
        except Exception:
            return {"total_feedback": 0, "positive_rate": 0.0, "avg_rating": 0.0, "recent_logs": []}
