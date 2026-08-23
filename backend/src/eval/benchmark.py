"""
Benchmark Evaluation Suite for Health Insurance RAG Pipeline.

Runs end-to-end evaluation computing:
1. Determination Accuracy across expanded policy dataset
2. Retrieval Metrics (@Precision, @Recall, MRR)
3. Answer Generation Metrics (Answer Correctness & Answer Relevance)
4. User Feedback Analytics
"""

import os
import json
from backend.src.agents.orchestrator import AgentOrchestrator
from backend.src.eval.evaluator import RAGEvaluator


def run_evaluation():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))
    records_dir = os.path.join(data_dir, "records")
    orchestrator = AgentOrchestrator(data_dir)
    evaluator = RAGEvaluator()

    expected_determinations = {
        "CR-8831": "ACTION_REQUIRED_PENDED",
        "CR-9012": "APPROVED",
        "CR-4510": "DENIED_EXCLUDED",
        "CR-5520": "APPROVED",
        "CR-7734": "APPROVED"
    }

    ground_truth_policies = {
        "CR-8831": ["MP-102", "CG-012"],
        "CR-9012": ["MP-204", "CG-012"],
        "CR-4510": ["MP-305", "CG-045"],
        "CR-5520": ["MP-103", "CG-012"],
        "CR-7734": ["MP-306", "CG-050"]
    }

    reference_ground_truths = {
        "CR-8831": "Request pended for conservative physical therapy documentation for Total Knee Arthroplasty under policy MP-102 and guideline CG-012.",
        "CR-9012": "Approved for Lumbar Spinal Fusion (L4-L5) as patient completed 12 weeks of conservative therapy with severe instability documented per MP-204.",
        "CR-4510": "Denied and excluded because Cardiac MRI requested for routine screening without primary indication or specialist consultation per MP-305.",
        "CR-5520": "Approved for Total Hip Arthroplasty as patient completed 10 weeks of physical therapy (exceeding 8-week policy requirement) with severe joint space narrowing per MP-103.",
        "CR-7734": "Approved for Cervical Spine MRI as patient demonstrated right upper extremity radiculopathy and completed 6 weeks of conservative therapy per MP-306 and CG-050."
    }

    total_cases = 0
    correct_determinations = 0
    total_citations = 0

    precisions = []
    recalls = []
    mrrs = []
    correctness_scores = []
    relevance_scores = []

    print("==========================================================================")
    print("      INSURANCE RAG PIPELINE EVALUATION BENCHMARK SUITE RUNNER            ")
    print("==========================================================================")

    for fname in sorted(os.listdir(records_dir)):
        if fname.endswith(".json"):
            fpath = os.path.join(records_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                raw_case = json.load(f)
                case_id = raw_case.get("case_id")
                
                decision, trace = orchestrator.run_investigation(raw_case)
                expected = expected_determinations.get(case_id, "UNKNOWN")
                is_correct = (decision.overall_status == expected)

                total_cases += 1
                if is_correct:
                    correct_determinations += 1
                total_citations += len(decision.citations)

                # 1. Retrieval Metrics (@Precision, @Recall, MRR)
                retrieved_docs = list(set([c.policy_id for c in decision.citations]))
                gt_docs = ground_truth_policies.get(case_id, [])
                ret_metrics = evaluator.evaluate_retrieval(retrieved_docs, gt_docs, k=3)

                precisions.append(ret_metrics["precision_at_k"])
                recalls.append(ret_metrics["recall_at_k"])
                mrrs.append(ret_metrics["mrr"])

                # 2. Generation Metrics (Correctness & Relevance)
                query_str = f"Coverage criteria for {raw_case.get('requested_procedure')} CPT {raw_case.get('cpt_code')} diagnosis {raw_case.get('diagnosis')}"
                ref_ans = reference_ground_truths.get(case_id, decision.summary_recommendation)
                gen_metrics = evaluator.evaluate_generation(query_str, decision.summary_recommendation, reference_answer=ref_ans)

                correctness_scores.append(gen_metrics["answer_correctness"])
                relevance_scores.append(gen_metrics["answer_relevance"])

                print(f"\n[CASE] {case_id} ({raw_case.get('patient_name')}):")
                print(f"  - Procedure: {decision.requested_procedure}")
                print(f"  - Status Match: {decision.overall_status} vs Expected {expected} -> {'[PASS]' if is_correct else '[FAIL]'}")
                print(f"  - Retrieval Metrics: Precision@3 = {ret_metrics['precision_at_k'] * 100:.1f}% | Recall@3 = {ret_metrics['recall_at_k'] * 100:.1f}% | MRR = {ret_metrics['mrr']:.2f}")
                print(f"  - Generation Metrics: Answer Correctness = {gen_metrics['answer_correctness'] * 100:.1f}% | Answer Relevance = {gen_metrics['answer_relevance'] * 100:.1f}%")
                print(f"  - Citations Attached: {len(decision.citations)}")

    avg_accuracy = (correct_determinations / total_cases) * 100 if total_cases > 0 else 0
    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    avg_mrr = sum(mrrs) / len(mrrs) if mrrs else 0.0
    avg_correctness = sum(correctness_scores) / len(correctness_scores) if correctness_scores else 0.0
    avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0

    feedback_summary = evaluator.get_feedback_summary()

    print("\n==========================================================================")
    print("                          FINAL EVALUATION REPORT                         ")
    print("==========================================================================")
    print(f"  Overall Determination Accuracy:   {avg_accuracy:.1f}% ({correct_determinations}/{total_cases})")
    print(f"  Retrieval @Precision (P@3):      {avg_precision * 100:.1f}%")
    print(f"  Retrieval @Recall (R@3):         {avg_recall * 100:.1f}%")
    print(f"  Retrieval MRR:                   {avg_mrr:.3f}")
    print(f"  Answer Generation Correctness:   {avg_correctness * 100:.1f}%")
    print(f"  Answer Generation Relevance:     {avg_relevance * 100:.1f}%")
    print(f"  User Feedback Positivity Rate:   {feedback_summary['positive_rate']:.1f}% ({feedback_summary['total_feedback']} logs)")
    print("==========================================================================")


if __name__ == "__main__":
    run_evaluation()
