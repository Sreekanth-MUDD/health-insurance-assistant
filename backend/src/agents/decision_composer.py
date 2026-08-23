from typing import List
from backend.src.models.schemas import (
    PatientClinicalSummary,
    CoverageRequirement,
    CoverageDetermination,
    Citation,
    DocumentChunk
)

class DecisionComposerAgent:
    def compose_decision(
        self,
        summary: PatientClinicalSummary,
        requirements: List[CoverageRequirement],
        missing_items: List[str],
        conflicts: List[str],
        has_critical_exclusion: bool,
        policy_chunks: List[DocumentChunk]
    ) -> CoverageDetermination:

        citations: List[Citation] = []
        for req in requirements:
            for chunk in policy_chunks:
                if chunk.doc_id == req.policy_source_id:
                    citations.append(Citation(
                        requirement_id=req.requirement_id,
                        policy_id=chunk.doc_id,
                        section_heading=chunk.section_heading,
                        quoted_text=chunk.content[:200] + "...",
                        source_type=chunk.doc_type
                    ))
                    break

        if has_critical_exclusion:
            overall_status = "DENIED_EXCLUDED"
            confidence = 0.95
            rec = f"Prior Authorization DENIED for {summary.patient_name} due to absolute safety exclusion or contraindication."
            hitl_reason = "Safety Exclusion Triggered - Escalate to Medical Director"
        elif missing_items:
            overall_status = "ACTION_REQUIRED_PENDED"
            confidence = 0.88
            rec = f"Prior Authorization PENDED for {summary.patient_name}. Additional documentation required before final determination."
            hitl_reason = f"Missing {len(missing_items)} required clinical document item(s)."
        elif any(r.status == "MISSING_EVIDENCE" for r in requirements):
            overall_status = "ACTION_REQUIRED_PENDED"
            confidence = 0.82
            rec = f"Prior Authorization PENDED for {summary.patient_name}. Incomplete evidence."
            hitl_reason = "Incomplete evidence in patient record."
        else:
            overall_status = "APPROVED"
            confidence = 0.96
            rec = f"Prior Authorization RECOMMENDED FOR APPROVAL for {summary.patient_name}. All medical necessity criteria satisfied."
            hitl_reason = None

        return CoverageDetermination(
            case_id=summary.case_id,
            patient_name=summary.patient_name,
            requested_procedure=summary.requested_procedure,
            overall_status=overall_status,
            confidence_score=confidence,
            summary_recommendation=rec,
            requirements=requirements,
            missing_evidence_items=missing_items,
            detected_conflicts=conflicts,
            citations=citations,
            hitl_reason=hitl_reason
        )
