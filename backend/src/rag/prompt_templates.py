"""
Prompt Templates Module for Health Insurance RAG Pipeline.

Provides structured prompt templates for conversational QA, prior auth analysis,
medical necessity evaluation, and citation formatting.
"""

from typing import List
from backend.src.models.schemas import DocumentChunk


class PromptTemplateManager:
    """
    Manages prompt templates and context formatting for LLM generation.
    """

    SYSTEM_BASE_PROMPT = (
        "You are an expert Health Insurance Prior Authorization & Policy AI Assistant.\n"
        "Your task is to provide accurate, evidence-backed answers using ONLY the provided policy documents and clinical guidelines.\n"
        "CRITICAL INSTRUCTIONS:\n"
        "1. Every factual statement must be supported by a retrieved policy chunk.\n"
        "2. Include precise citations referencing the Document ID and Section Heading.\n"
        "3. If evidence is missing or ambiguous, explicitly state what document/clinical record is required.\n"
        "4. Do not invent rules or speculate outside the provided context."
    )

    @staticmethod
    def format_context_chunks(chunks: List[DocumentChunk]) -> str:
        formatted_blocks = []
        for idx, chunk in enumerate(chunks, 1):
            block = (
                f"--- [CHUNK {idx}] ---\n"
                f"Document ID: {chunk.doc_id}\n"
                f"Title: {chunk.doc_title}\n"
                f"Section: {chunk.section_heading}\n"
                f"Content:\n{chunk.content}\n"
            )
            formatted_blocks.append(block)
        return "\n".join(formatted_blocks)

    @classmethod
    def build_qa_prompt(cls, query: str, chunks: List[DocumentChunk]) -> str:
        context_str = cls.format_context_chunks(chunks)
        prompt = (
            f"Retrieved Policy & Guideline Chunks:\n"
            f"{context_str}\n\n"
            f"User Question: {query}\n\n"
            f"Instructions:\n"
            f"Answer the user's question clearly. Format citations as [DocID - SectionHeading].\n"
            f"Provide a structured, auditable response."
        )
        return prompt

    @classmethod
    def build_investigation_prompt(cls, summary_str: str, chunks: List[DocumentChunk]) -> str:
        context_str = cls.format_context_chunks(chunks)
        prompt = (
            f"Patient Case Summary:\n{summary_str}\n\n"
            f"Retrieved Medical Policies & Clinical Guidelines:\n{context_str}\n\n"
            f"Task: Evaluate coverage requirements, missing evidence, and determine overall approval status.\n"
            f"Output must be structured and cite every evaluated criterion."
        )
        return prompt
