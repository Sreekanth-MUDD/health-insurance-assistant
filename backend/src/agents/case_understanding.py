from typing import Dict, Any
from backend.src.models.schemas import PatientClinicalSummary

class CaseUnderstandingAgent:
    def process_case(self, raw_case: Dict[str, Any]) -> PatientClinicalSummary:
        case_id = raw_case.get("case_id", "UNKNOWN")
        patient_name = raw_case.get("patient_name", "Unknown Patient")
        age = raw_case.get("age", 0)
        gender = raw_case.get("gender", "")
        plan_type = raw_case.get("plan_type", "")
        requested_procedure = raw_case.get("requested_procedure", "")
        cpt_code = str(raw_case.get("cpt_code", ""))
        icd10_code = str(raw_case.get("icd10_code", ""))
        diagnosis = raw_case.get("diagnosis", "")

        clinical_history = raw_case.get("clinical_history", {})
        symptom_duration = clinical_history.get("symptom_duration", "")

        # Extract conservative care
        conservative_care_weeks = 0
        conservative_care_details = []
        for treat in clinical_history.get("conservative_treatments", []):
            ttype = treat.get("treatment_type") or treat.get("type") or ""
            dur = treat.get("duration_weeks", 0)
            if "physical therapy" in ttype.lower() or "pt" in ttype.lower() or "rehab" in ttype.lower() or "traction" in ttype.lower():
                conservative_care_weeks += dur
            details_str = f"{ttype}: {dur} weeks" if dur else f"{ttype}"
            if "notes" in treat:
                details_str += f" ({treat['notes']})"
            conservative_care_details.append(details_str)

        # Extract imaging (support list or dict)
        imaging_obj = clinical_history.get("imaging_reports") or clinical_history.get("imaging")
        imaging_available = False
        imaging_findings = ""

        if isinstance(imaging_obj, list) and len(imaging_obj) > 0:
            imaging_available = True
            imaging_findings = "; ".join([f"{img.get('modality')}: {img.get('findings')}" for img in imaging_obj if isinstance(img, dict)])
        elif isinstance(imaging_obj, dict) and imaging_obj:
            imaging_available = True
            imaging_findings = f"{imaging_obj.get('modality')}: {imaging_obj.get('findings')}"

        # Extract contraindications & devices
        contraindications = []
        for dev in clinical_history.get("medical_devices", []):
            dname = dev.get("device_name", "")
            contraindications.append(f"Device: {dname}")

        return PatientClinicalSummary(
            case_id=case_id,
            patient_name=patient_name,
            age=age,
            gender=gender,
            plan_type=plan_type,
            requested_procedure=requested_procedure,
            cpt_code=cpt_code,
            icd10_code=icd10_code,
            diagnosis=diagnosis,
            symptom_duration=symptom_duration,
            conservative_care_weeks=conservative_care_weeks,
            conservative_care_details=conservative_care_details,
            imaging_available=imaging_available,
            imaging_findings=imaging_findings,
            contraindications=contraindications,
            raw_history=clinical_history
        )
