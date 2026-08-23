"""
AI Guardrails Module for Health Insurance RAG Pipeline.

Implements Input Guardrails (PII masking, prompt injection checks, domain scope verification)
and Output Guardrails (groundedness verification, hallucination detection, citation checking).
"""

import re
from typing import List, Tuple, Dict, Any
from backend.src.models.schemas import DocumentChunk


class AIGuardrails:
    """
    AI Guardrails enforcement layer for inputs and LLM outputs.
    """

    # Common PII Regex Patterns
    SSN_PATTERN = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')
    PHONE_PATTERN = re.compile(r'\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}\b')
    EMAIL_PATTERN = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
    MRN_PATTERN = re.compile(r'\bMRN[:#\s]*\d{6,10}\b', re.IGNORECASE)

    # Injection Patterns
    INJECTION_PATTERNS = [
        r'ignore\s+previous\s+instructions',
        r'ignore\s+above\s+rules',
        r'you\s+are\s+now\s+DAN',
        r'system\s+override',
        r'bypass\s+security'
    ]

    # Domain Scope Keywords
    DOMAIN_KEYWORDS = [
        'policy', 'coverage', 'cpt', 'icd', 'auth', 'authorization', 'insurance',
        'claim', 'denial', 'appeal', 'knee', 'spine', 'fusion', 'therapy', 'medical',
        'necessity', 'guideline', 'patient', 'doctor', 'treatment', 'surgery'
    ]

    @classmethod
    def sanitize_input(cls, user_query: str) -> Dict[str, Any]:
        """
        Executes Input Guardrails: PII masking, injection checks, and scope validation.
        """
        sanitized_query = user_query
        pii_detected = []

        # 1. PII Masking
        if cls.SSN_PATTERN.search(sanitized_query):
            sanitized_query = cls.SSN_PATTERN.sub('[REDACTED_SSN]', sanitized_query)
            pii_detected.append('SSN')
        if cls.PHONE_PATTERN.search(sanitized_query):
            sanitized_query = cls.PHONE_PATTERN.sub('[REDACTED_PHONE]', sanitized_query)
            pii_detected.append('PHONE')
        if cls.EMAIL_PATTERN.search(sanitized_query):
            sanitized_query = cls.EMAIL_PATTERN.sub('[REDACTED_EMAIL]', sanitized_query)
            pii_detected.append('EMAIL')
        if cls.MRN_PATTERN.search(sanitized_query):
            sanitized_query = cls.MRN_PATTERN.sub('[REDACTED_MRN]', sanitized_query)
            pii_detected.append('MRN')

        # 2. Prompt Injection Check
        is_injection = False
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, user_query, re.IGNORECASE):
                is_injection = True
                break

        # 3. Domain Scope Check
        query_words = set(re.findall(r'\w+', user_query.lower()))
        is_in_scope = bool(query_words.intersection(set(cls.DOMAIN_KEYWORDS)))

        return {
            "sanitized_query": sanitized_query,
            "pii_masked": len(pii_detected) > 0,
            "pii_types": pii_detected,
            "is_injection_risk": is_injection,
            "is_in_scope": is_in_scope,
            "passed": not is_injection
        }

    @classmethod
    def validate_output(cls, llm_response: str, retrieved_chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """
        Executes Output Guardrails: Groundedness check and citation validation.
        """
        if not llm_response:
            return {"groundedness_score": 0.0, "has_citations": False, "passed": False}

        # 1. Calculate Groundedness Score based on token overlap with retrieved context
        context_words = set()
        for chunk in retrieved_chunks:
            context_words.update(re.findall(r'\w+', chunk.content.lower()))

        response_words = [w.lower() for w in re.findall(r'\w+', llm_response) if len(w) > 3]
        if not response_words:
            groundedness_score = 1.0
        else:
            supported_count = sum(1 for w in response_words if w in context_words)
            groundedness_score = min(1.0, supported_count / len(response_words))

        # 2. Check Citation Presence
        has_citations = bool(re.search(r'\[.*\]|\b(MP-\d+|CG-\d+|Section|Policy)\b', llm_response, re.IGNORECASE))

        passed = groundedness_score >= 0.3 and (has_citations or not retrieved_chunks)

        return {
            "groundedness_score": round(groundedness_score, 3),
            "has_citations": has_citations,
            "passed": passed
        }
