from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_type: Literal["medical_policy", "clinical_guideline", "patient_record"]
    section_id: str
    section_heading: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)

class PatientClinicalSummary(BaseModel):
    case_id: str
    patient_name: str
    age: int
    gender: str
    plan_type: str
    requested_procedure: str
    cpt_code: str
    icd10_code: str
    diagnosis: str
    symptom_duration: str
    conservative_care_weeks: int = 0
    conservative_care_details: List[str] = Field(default_factory=list)
    imaging_available: bool = False
    imaging_findings: str = ""
    contraindications: List[str] = Field(default_factory=list)
    raw_history: Dict[str, Any] = Field(default_factory=dict)

class CoverageRequirement(BaseModel):
    requirement_id: str
    category: str
    description: str
    status: Literal["SATISFIED", "PARTIALLY_SATISFIED", "NOT_SATISFIED", "MISSING_EVIDENCE", "EXCLUDED"]
    evidence_found: str
    missing_documentation: Optional[str] = None
    policy_source_id: str
    policy_section: str
    confidence: float = 1.0

class Citation(BaseModel):
    requirement_id: str
    policy_id: str
    section_heading: str
    quoted_text: str
    source_type: str

class CoverageDetermination(BaseModel):
    case_id: str
    patient_name: str
    requested_procedure: str
    overall_status: Literal["APPROVED", "ACTION_REQUIRED_PENDED", "ESCALATED_CONFLICT", "DENIED_EXCLUDED"]
    confidence_score: float
    summary_recommendation: str
    requirements: List[CoverageRequirement]
    missing_evidence_items: List[str]
    detected_conflicts: List[str]
    citations: List[Citation]
    hitl_reason: Optional[str] = None

class TraceStep(BaseModel):
    step_index: int
    agent_name: str
    action_type: str
    input_summary: str
    output_summary: str
    timestamp: str
    details: Optional[Dict[str, Any]] = None
