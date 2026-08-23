from typing import List, Tuple
from backend.src.models.schemas import DocumentChunk, PatientClinicalSummary
from backend.src.rag.hybrid_retriever import HybridRetriever

class ClinicalEvidenceAgent:
    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever

    def retrieve_clinical_guidelines(self, subqueries: List[str], summary: PatientClinicalSummary) -> List[Tuple[DocumentChunk, float]]:
        matched_chunks: List[Tuple[DocumentChunk, float]] = []
        seen_ids = set()

        for q in subqueries:
            results = self.retriever.search(q, top_k=3, doc_type_filter="clinical_guideline")
            for chunk, score in results:
                if chunk.chunk_id not in seen_ids:
                    seen_ids.add(chunk.chunk_id)
                    matched_chunks.append((chunk, score))

        return sorted(matched_chunks, key=lambda x: x[1], reverse=True)
