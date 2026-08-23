import os
from backend.src.rag.chunker import DocumentChunker
from backend.src.rag.hybrid_retriever import HybridRetriever

def test_chunker_and_retriever():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    chunker = DocumentChunker(data_dir=data_dir)
    chunks = chunker.load_and_chunk_all()
    
    assert len(chunks) > 0, "No chunks loaded from data dir!"
    print(f"Loaded {len(chunks)} document chunks.")

    retriever = HybridRetriever(chunks)
    
    # Test query 1
    results = retriever.search("Total knee replacement conservative therapy physical therapy requirements", top_k=3)
    assert len(results) > 0, "Retriever returned no results for query 1"
    top_chunk, score = results[0]
    print(f"\nQuery 1 Top Match: {top_chunk.doc_title} (Section: {top_chunk.section_heading}) - RRF Score: {score:.4f}")
    assert "MP-102" in top_chunk.doc_id or "CG-012" in top_chunk.doc_id

    # Test query 2
    results_spine = retriever.search("lumbar spinal fusion spondylolisthesis conservative care", top_k=3)
    assert len(results_spine) > 0
    top_spine_chunk, spine_score = results_spine[0]
    print(f"Query 2 Top Match: {top_spine_chunk.doc_title} - RRF Score: {spine_score:.4f}")
    assert "MP-204" in top_spine_chunk.doc_id or "CG-012" in top_spine_chunk.doc_id

    print("Phase 1 test passed successfully!")

if __name__ == "__main__":
    test_chunker_and_retriever()
