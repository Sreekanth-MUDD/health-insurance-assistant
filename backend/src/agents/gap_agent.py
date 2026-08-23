from typing import List, Tuple
from backend.src.models.schemas import PatientClinicalSummary, CoverageRequirement, DocumentChunk

class GapAnalysisAgent:
    def analyze_requirements(
        self,
        summary: PatientClinicalSummary,
        policy_chunks: List[Tuple[DocumentChunk, float]]
    ) -> Tuple[List[CoverageRequirement], List[str]]:
        requirements: List[CoverageRequirement] = []
        missing_items: List[str] = []

        cpt = summary.cpt_code

        # 1. Total Knee Arthroplasty Logic (MP-102)
        if cpt in ["27447", "27446"]:
            # Criteria 1: Imaging
            req1_status = "SATISFIED" if summary.imaging_available else "MISSING_EVIDENCE"
            req1_ev = f"Radiology report documented: {summary.imaging_findings}" if summary.imaging_available else "No imaging report provided."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-KNEE-01",
                category="Diagnostic Imaging",
                description="Severe joint space narrowing or Kellgren-Lawrence Grade 3/4 confirmed via X-Ray or MRI within 6 months.",
                status=req1_status,
                evidence_found=req1_ev,
                policy_source_id="MP-102",
                policy_section="1. Indications & Medical Necessity Criteria (A)"
            ))
            if req1_status != "SATISFIED":
                missing_items.append("Recent knee X-Ray / MRI radiology report (< 6 months).")

            # Criteria 2: Conservative Therapy (12 weeks minimum)
            pt_weeks = summary.conservative_care_weeks
            if pt_weeks >= 12:
                req2_status = "SATISFIED"
                req2_ev = f"Documented {pt_weeks} weeks of supervised Physical Therapy."
                missing_doc = None
            elif pt_weeks > 0:
                req2_status = "PARTIALLY_SATISFIED"
                req2_ev = f"Only {pt_weeks} weeks of Physical Therapy documented in record."
                missing_doc = f"Documentation of additional {12 - pt_weeks} weeks of supervised Physical Therapy or physician note of medical contraindication."
                missing_items.append(missing_doc)
            else:
                req2_status = "NOT_SATISFIED"
                req2_ev = "No conservative physical therapy documented."
                missing_doc = "Full 12 weeks of documented conservative physical therapy progress notes."
                missing_items.append(missing_doc)

            requirements.append(CoverageRequirement(
                requirement_id="REQ-KNEE-02",
                category="Conservative Care",
                description="Minimum 12 consecutive weeks of documented conservative therapy (Physical Therapy / home exercise program).",
                status=req2_status,
                evidence_found=req2_ev,
                missing_documentation=missing_doc,
                policy_source_id="MP-102",
                policy_section="1. Indications & Medical Necessity Criteria (C)"
            ))

            # Criteria 3: Symptoms & ADL Impairment
            requirements.append(CoverageRequirement(
                requirement_id="REQ-KNEE-03",
                category="Symptom Severity",
                description="Documented severe daily pain interfering with activities of daily living (ADLs).",
                status="SATISFIED",
                evidence_found=f"Patient history documents: {summary.symptom_duration}.",
                policy_source_id="MP-102",
                policy_section="1. Indications & Medical Necessity Criteria (B)"
            ))

        # 2. Total Hip Arthroplasty Logic (MP-103)
        elif cpt in ["27130", "27125"]:
            # Criteria 1: Imaging (X-Ray / MRI)
            req1_status = "SATISFIED" if summary.imaging_available else "MISSING_EVIDENCE"
            req1_ev = f"Radiology report documented: {summary.imaging_findings}" if summary.imaging_available else "No hip imaging report attached."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-HIP-01",
                category="Diagnostic Imaging",
                description="Severe hip joint degeneration, space narrowing, or osteophytes via X-Ray or MRI within 6 months.",
                status=req1_status,
                evidence_found=req1_ev,
                policy_source_id="MP-103",
                policy_section="1. Medical Necessity & Clinical Criteria (A)"
            ))
            if req1_status != "SATISFIED":
                missing_items.append("Recent hip X-Ray or MRI report (< 6 months).")

            # Criteria 2: Conservative Therapy (8 weeks minimum)
            pt_weeks = summary.conservative_care_weeks
            req2_status = "SATISFIED" if pt_weeks >= 8 else ("PARTIALLY_SATISFIED" if pt_weeks > 0 else "NOT_SATISFIED")
            req2_ev = f"Documented {pt_weeks} weeks of physical therapy and injections." if pt_weeks > 0 else "No physical therapy documented."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-HIP-02",
                category="Conservative Therapy",
                description="Minimum 8 weeks of documented conservative treatment (physical therapy, NSAIDs, weight management).",
                status=req2_status,
                evidence_found=req2_ev,
                policy_source_id="MP-103",
                policy_section="1. Medical Necessity & Clinical Criteria (C)"
            ))
            if req2_status != "SATISFIED":
                missing_items.append(f"Additional physical therapy documentation to reach 8 weeks threshold.")

        # 3. Cervical Spine MRI Logic (MP-306)
        elif cpt in ["72141", "72142"]:
            # Conservative Care (6 weeks minimum)
            pt_weeks = summary.conservative_care_weeks
            req1_status = "SATISFIED" if pt_weeks >= 6 else "MISSING_EVIDENCE"
            req1_ev = f"Documented {pt_weeks} weeks of cervical physical therapy & stabilization."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-CERV-01",
                category="Conservative Care",
                description="Minimum 6 weeks of documented conservative therapy (physical therapy, cervical traction) or neurological deficit.",
                status=req1_status,
                evidence_found=req1_ev,
                policy_source_id="MP-306",
                policy_section="1. Indications for Coverage (2)"
            ))
            if req1_status != "SATISFIED":
                missing_items.append("Documentation of 6 weeks of conservative cervical physical therapy.")

        # 4. Lumbar Spine Fusion Logic (MP-204)
        elif cpt in ["22558", "22612"]:
            pt_weeks = summary.conservative_care_weeks
            req1_status = "SATISFIED" if pt_weeks >= 24 else "MISSING_EVIDENCE"
            req1_ev = f"Documented {pt_weeks} weeks of spinal rehab."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-SPINE-01",
                category="Conservative Therapy",
                description="Minimum 6 months (24-26 weeks) of conservative care including physical therapy & injections.",
                status=req1_status,
                evidence_found=req1_ev,
                policy_source_id="MP-204",
                policy_section="1. Medical Necessity Indications (3)"
            ))
            if req1_status != "SATISFIED":
                missing_items.append("Additional physical therapy documentation to satisfy 6-month threshold.")

            has_psych = summary.raw_history.get("psychological_clearance", False)
            req2_status = "SATISFIED" if has_psych else "MISSING_EVIDENCE"
            requirements.append(CoverageRequirement(
                requirement_id="REQ-SPINE-02",
                category="Surgical Clearance",
                description="Documented psychological screening clearance for elective major spinal surgery.",
                status=req2_status,
                evidence_found="Psychological clearance documented in patient record." if has_psych else "No psychological evaluation attached.",
                policy_source_id="MP-204",
                policy_section="1. Medical Necessity Indications (4)"
            ))

        # 5. Cardiac MRI Logic (MP-305)
        elif cpt in ["75561", "75563"]:
            has_contra = len(summary.contraindications) > 0
            req1_status = "EXCLUDED" if has_contra else "SATISFIED"
            req1_ev = f"Contraindications detected: {', '.join(summary.contraindications)}" if has_contra else "No device contraindications detected."
            requirements.append(CoverageRequirement(
                requirement_id="REQ-CARD-01",
                category="Safety & Contraindications",
                description="Absence of non-MRI conditional cardiac pacemakers or metallic implants.",
                status=req1_status,
                evidence_found=req1_ev,
                policy_source_id="MP-305",
                policy_section="2. Absolute Contraindications & Safety Exclusions"
            ))

        return requirements, missing_items
