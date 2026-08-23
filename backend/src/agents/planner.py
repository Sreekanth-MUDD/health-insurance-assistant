from typing import List, Dict
from backend.src.models.schemas import PatientClinicalSummary

class QueryPlannerAgent:
    def generate_subqueries(self, summary: PatientClinicalSummary) -> Dict[str, List[str]]:
        proc = summary.requested_procedure
        cpt = summary.cpt_code
        icd = summary.icd10_code
        plan = summary.plan_type
        diag = summary.diagnosis

        policy_queries = [
            f"{proc} CPT {cpt} medical necessity indications criteria",
            f"{plan} {proc} conservative treatment physical therapy duration requirements",
            f"{proc} CPT {cpt} plan exclusions and contraindications"
        ]

        clinical_queries = [
            f"Physical therapy conservative management criteria for {diag}",
            f"Preoperative imaging recency requirements for {proc}"
        ]

        return {
            "policy_subqueries": policy_queries,
            "clinical_subqueries": clinical_queries
        }
