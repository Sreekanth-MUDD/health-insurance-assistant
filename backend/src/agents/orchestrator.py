"""
Agent Orchestrator Module for Enterprise Health Insurance Prior Auth RAG Pipeline.

Orchestrates multi-agent investigation workflow adhering strictly to:
Documents -> Text Cleaning -> Semantic Chunking -> Vector Storage -> Hybrid Search + Reranker -> Prompt Template + Guardrails -> Citation-Backed Response.
"""

import os
import datetime
from typing import Dict, Any, List, Tuple
from backend.src.models.schemas import CoverageDetermination, TraceStep
from backend.src.rag.chunker import DocumentChunker
from backend.src.rag.hybrid_retriever import HybridRetriever
from backend.src.rag.prompt_templates import PromptTemplateManager
from backend.src.rag.guardrails import AIGuardrails
from backend.src.agents.case_understanding import CaseUnderstandingAgent
from backend.src.agents.planner import QueryPlannerAgent
from backend.src.agents.policy_agent import PolicyRetrievalAgent
from backend.src.agents.clinical_agent import ClinicalEvidenceAgent
from backend.src.agents.gap_agent import GapAnalysisAgent
from backend.src.agents.conflict_resolution import ConflictResolutionAgent
from backend.src.agents.decision_composer import DecisionComposerAgent


class AgentOrchestrator:
    def __init__(self, data_dir: str = None):
        if not data_dir:
            data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
        self.data_dir = data_dir
        
        # 1. Document Text Cleaning & Semantic Chunking
        self.chunker = DocumentChunker(data_dir)
        self.chunks = self.chunker.load_and_chunk_all()
        
        # 2. Hybrid Vector + BM25 Search Engine with Reranker
        self.retriever = HybridRetriever(self.chunks)
        self.prompt_manager = PromptTemplateManager()

        self.case_agent = CaseUnderstandingAgent()
        self.planner_agent = QueryPlannerAgent()
        self.policy_agent = PolicyRetrievalAgent(self.retriever)
        self.clinical_agent = ClinicalEvidenceAgent(self.retriever)
        self.gap_agent = GapAnalysisAgent()
        self.conflict_agent = ConflictResolutionAgent()
        self.composer_agent = DecisionComposerAgent()

    def run_investigation(self, raw_case: Dict[str, Any]) -> Tuple[CoverageDetermination, List[TraceStep]]:
        trace: List[TraceStep] = []
        step_idx = 1

        # Step 1: Case Understanding & Guardrail Check
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        input_guard = AIGuardrails.sanitize_input(str(raw_case))
        summary = self.case_agent.process_case(raw_case)
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Case Understanding Agent",
            action_type="Structured Entity Extraction & Input Guardrail Check",
            input_summary=f"Case ID {raw_case.get('case_id')} ({raw_case.get('patient_name')})",
            output_summary=f"Extracted procedure: {summary.requested_procedure} (CPT {summary.cpt_code}, ICD {summary.icd10_code}) | Guardrails: PII Masked={input_guard['pii_masked']}",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 2: Query Planning
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        subqueries = self.planner_agent.generate_subqueries(summary)
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Query Decomposition Planner",
            action_type="Sub-Query Generation",
            input_summary=f"Procedure CPT {summary.cpt_code}",
            output_summary=f"Generated {len(subqueries['policy_subqueries'])} policy queries & {len(subqueries['clinical_subqueries'])} clinical queries",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 3: Policy Hybrid Retrieval & Cross-Encoder Reranking
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        policy_results = self.policy_agent.retrieve_policies(subqueries["policy_subqueries"], summary)
        policy_chunks = [c for c, score in policy_results]
        p_titles = ", ".join(list(set([c.doc_id for c in policy_chunks])))
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Policy Retrieval Agent",
            action_type="Hybrid BM25 + Vector Search + Cross-Encoder Reranker",
            input_summary=f"Queries: {subqueries['policy_subqueries'][0][:40]}...",
            output_summary=f"Retrieved & Reranked {len(policy_chunks)} top policy chunks ({p_titles})",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 4: Clinical Hybrid Retrieval & Cross-Encoder Reranking
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        clinical_results = self.clinical_agent.retrieve_clinical_guidelines(subqueries["clinical_subqueries"], summary)
        clinical_chunks = [c for c, score in clinical_results]
        c_titles = ", ".join(list(set([c.doc_id for c in clinical_chunks])))
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Clinical Evidence Agent",
            action_type="Hybrid Search + Reranker Guideline Retrieval",
            input_summary=f"Queries: {subqueries['clinical_subqueries'][0][:40]}...",
            output_summary=f"Retrieved & Reranked {len(clinical_chunks)} clinical guideline chunks ({c_titles})",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 5: Gap & Requirement Analysis
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        reqs, missing_items = self.gap_agent.analyze_requirements(summary, policy_results)
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Requirement & Gap Agent",
            action_type="Medical Necessity Criteria Evaluation",
            input_summary=f"Patient Record vs {len(reqs)} Policy Requirements",
            output_summary=f"Evaluated {len(reqs)} requirements. Identified {len(missing_items)} missing documentation items.",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 6: Conflict Resolution
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        conflicts, has_critical_exclusion = self.conflict_agent.evaluate_conflicts(summary, reqs)
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Conflict Resolution Agent",
            action_type="Policy Hierarchy & Precedence Check",
            input_summary=f"Evaluated {len(reqs)} requirements for exclusions",
            output_summary=f"Detected {len(conflicts)} policy conflicts/exclusions. Excluded: {has_critical_exclusion}",
            timestamp=now_str
        ))
        step_idx += 1

        # Step 7: Decision Composition & Citation Mapping
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        decision = self.composer_agent.compose_decision(
            summary=summary,
            requirements=reqs,
            missing_items=missing_items,
            conflicts=conflicts,
            has_critical_exclusion=has_critical_exclusion,
            policy_chunks=policy_chunks + clinical_chunks
        )
        trace.append(TraceStep(
            step_index=step_idx,
            agent_name="Citation & Audit Agent",
            action_type="Decision Composition & Citation Mapping",
            input_summary="Evidence & Requirement Matrix",
            output_summary=f"Final Determination: {decision.overall_status} (Confidence: {decision.confidence_score*100:.1f}%, Citations: {len(decision.citations)})",
            timestamp=now_str
        ))

        return decision, trace
