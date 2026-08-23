import os
import json
from typing import List
from backend.src.models.schemas import DocumentChunk
from backend.src.rag.semantic_chunker import SemanticChunker

class DocumentChunker:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.semantic_chunker = SemanticChunker(max_chunk_sentences=3)

    def load_and_chunk_all(self) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []
        
        # Load Policies
        policies_dir = os.path.join(self.data_dir, "policies")
        if os.path.exists(policies_dir):
            for fname in os.listdir(policies_dir):
                if fname.endswith(".json"):
                    fpath = os.path.join(policies_dir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        chunks.extend(self._chunk_policy(data))

        # Load Guidelines
        guidelines_dir = os.path.join(self.data_dir, "guidelines")
        if os.path.exists(guidelines_dir):
            for fname in os.listdir(guidelines_dir):
                if fname.endswith(".json"):
                    fpath = os.path.join(guidelines_dir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        chunks.extend(self._chunk_guideline(data))

        # Load Records
        records_dir = os.path.join(self.data_dir, "records")
        if os.path.exists(records_dir):
            for fname in os.listdir(records_dir):
                if fname.endswith(".json"):
                    fpath = os.path.join(records_dir, fname)
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        chunks.extend(self._chunk_record(data))

        return chunks

    def _chunk_policy(self, data: dict) -> List[DocumentChunk]:
        chunks = []
        doc_id = data.get("policy_id", "")
        doc_title = data.get("title", "")
        cpt_codes = data.get("cpt_codes", [])
        icd10_codes = data.get("icd10_codes", [])
        plan_type = data.get("plan_type", "")

        for sec in data.get("sections", []):
            sem_chunks = self.semantic_chunker.semantic_chunk_section(
                doc_id=doc_id,
                doc_title=doc_title,
                doc_type="medical_policy",
                section_id=sec.get("section_id", ""),
                section_heading=sec.get("heading", ""),
                content=sec.get("content", ""),
                metadata={
                    "cpt_codes": cpt_codes,
                    "icd10_codes": icd10_codes,
                    "plan_type": plan_type,
                    "specialty": data.get("specialty", "")
                }
            )
            chunks.extend(sem_chunks)
        return chunks

    def _chunk_guideline(self, data: dict) -> List[DocumentChunk]:
        chunks = []
        doc_id = data.get("guideline_id", "")
        doc_title = data.get("title", "")
        
        for sec in data.get("sections", []):
            sem_chunks = self.semantic_chunker.semantic_chunk_section(
                doc_id=doc_id,
                doc_title=doc_title,
                doc_type="clinical_guideline",
                section_id=sec.get("section_id", ""),
                section_heading=sec.get("heading", ""),
                content=sec.get("content", ""),
                metadata={"guideline_id": doc_id}
            )
            chunks.extend(sem_chunks)
        return chunks

    def _chunk_record(self, data: dict) -> List[DocumentChunk]:
        case_id = data.get("case_id", "")
        patient = data.get("patient_name", "")
        proc = data.get("requested_procedure", "")
        history = json.dumps(data.get("clinical_history", {}), indent=2)

        content = f"Patient Case Record: {case_id} ({patient})\nProcedure: {proc} (CPT {data.get('cpt_code')})\nDiagnosis: {data.get('diagnosis')} (ICD {data.get('icd10_code')})\nHistory:\n{history}"
        
        chunk = DocumentChunk(
            chunk_id=f"RECORD_{case_id}",
            doc_id=case_id,
            doc_title=f"Patient Record - {patient} ({case_id})",
            doc_type="patient_record",
            section_id="clinical_history",
            section_heading="Clinical History & Documentation",
            content=content,
            metadata={
                "cpt_code": data.get("cpt_code"),
                "icd10_code": data.get("icd10_code"),
                "patient_name": patient
            }
        )
        return [chunk]
