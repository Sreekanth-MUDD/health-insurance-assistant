from typing import List, Tuple
from backend.src.models.schemas import CoverageRequirement, PatientClinicalSummary

class ConflictResolutionAgent:
    def evaluate_conflicts(
        self,
        summary: PatientClinicalSummary,
        requirements: List[CoverageRequirement]
    ) -> Tuple[List[str], bool]:
        conflicts: List[str] = []
        has_critical_exclusion = False

        for req in requirements:
            if req.status == "EXCLUDED":
                conflicts.append(f"CRITICAL SAFETY EXCLUSION: {req.description} ({req.evidence_found})")
                has_critical_exclusion = True
            elif req.status == "PARTIALLY_SATISFIED":
                conflicts.append(f"REQUIREMENT GAP: {req.description} - {req.evidence_found}")

        return conflicts, has_critical_exclusion
