"""
Semantic Chunker Module for Health Insurance Policy Documents.

Splits cleaned document text into semantically coherent chunks based on section context,
sentence boundaries, and length constraints while populating complete required metadata.
"""

import re
import datetime
from typing import List, Dict, Any
from backend.src.models.schemas import DocumentChunk
from backend.src.rag.text_cleaner import TextCleaner


def split_into_sentences(text: str) -> List[str]:
    # Split by sentence boundaries while preserving punctuation
    sentences = re.split(r'(?<=[.!?\n])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


class SemanticChunker:
    """
    Semantic Chunker that takes structured raw or cleaned documents and dynamically creates
    semantically coherent chunks based on sentence boundaries, topic shifts, and section context.
    """
    def __init__(self, max_chunk_sentences: int = 3, min_sentence_len: int = 15):
        self.max_chunk_sentences = max_chunk_sentences
        self.min_sentence_len = min_sentence_len
        self.cleaner = TextCleaner()

    def semantic_chunk_section(
        self,
        doc_id: str,
        doc_title: str,
        doc_type: str,
        section_id: str,
        section_heading: str,
        content: str,
        metadata: Dict[str, Any] = None
    ) -> List[DocumentChunk]:
        base_meta = metadata or {}
        
        # 1. Apply Text Cleaning Preprocessing
        cleaned_content = self.cleaner.clean_text(content)
        sentences = split_into_sentences(cleaned_content)
        if not sentences:
            return []

        chunks: List[DocumentChunk] = []
        current_sentences: List[str] = []
        chunk_counter = 1

        for sent in sentences:
            current_sentences.append(sent)

            # Form a chunk when sentence count reaches limit or bullet/heading starts
            if len(current_sentences) >= self.max_chunk_sentences or sent.endswith(":") or re.match(r'^\d+\.', sent):
                chunk_text = " ".join(current_sentences)
                chunk_id = f"{doc_id}_{section_id}_sem{chunk_counter}"
                
                full_content = f"[{doc_title} > {section_heading}]\n{chunk_text}"
                
                enriched_meta = {
                    **base_meta,
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "doc_type": doc_type,
                    "section_id": section_id,
                    "section_heading": section_heading,
                    "word_count": len(chunk_text.split()),
                    "char_length": len(chunk_text),
                    "semantic_seq": chunk_counter,
                    "indexed_at": datetime.datetime.now().isoformat()
                }

                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    doc_type=doc_type,
                    section_id=section_id,
                    section_heading=section_heading,
                    content=full_content,
                    metadata=enriched_meta
                ))
                chunk_counter += 1
                current_sentences = []

        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunk_id = f"{doc_id}_{section_id}_sem{chunk_counter}"
            full_content = f"[{doc_title} > {section_heading}]\n{chunk_text}"
            
            enriched_meta = {
                **base_meta,
                "doc_id": doc_id,
                "doc_title": doc_title,
                "doc_type": doc_type,
                "section_id": section_id,
                "section_heading": section_heading,
                "word_count": len(chunk_text.split()),
                "char_length": len(chunk_text),
                "semantic_seq": chunk_counter,
                "indexed_at": datetime.datetime.now().isoformat()
            }

            chunks.append(DocumentChunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                doc_title=doc_title,
                doc_type=doc_type,
                section_id=section_id,
                section_heading=section_heading,
                content=full_content,
                metadata=enriched_meta
            ))

        return chunks
