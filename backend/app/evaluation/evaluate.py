"""
evaluate.py - Automated RAG evaluation script.

Measures:
1. Retrieval Quality (no LLM API key needed!):
   - Precision@K
   - Recall@K (hit rate against expected source document)
   - MRR (Mean Reciprocal Rank)
2. End-to-End Answer Quality (pass --with-llm when OPENAI_API_KEY is set):
   - Answer correctness (required key financial numbers/terms present)
   - Citation accuracy (expected PDF present in backend-generated citations)
   - Abstention accuracy (unsupported questions safely abstained)
   - Groundedness / Hallucination check
3. Configuration comparison (pass --compare):
   - Compares Top-K = 3, 4, 5 and metadata filtering ON vs OFF.

Run from backend/ folder:
    python -m app.evaluation.evaluate
    python -m app.evaluation.evaluate --with-llm
    python -m app.evaluation.evaluate --compare
"""

import argparse
import json
import time
from pathlib import Path

from app.services.llm_service import generate_grounded_answer, is_abstention_response
from app.services.retriever import build_citations, retrieve_chunks
from app.services.vector_store import get_store_count

QUESTIONS_FILE = Path(__file__).resolve().parent / "test_questions.json"
RESULTS_FILE = Path(__file__).resolve().parent / "evaluation_results.json"
TABLE_FILE = Path(__file__).resolve().parent / "evaluation_results.md"


def load_questions():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def _markdown_cell(value, max_length=280):
    """Keep generated table cells readable and safe for Markdown."""
    text = " ".join(str(value or "").split()).replace("|", r"\|")
    if len(text) > max_length:
        text = text[: max_length - 3].rstrip() + "..."
    return text


def render_results_table(questions, detailed):
    """Render measured end-to-end results as a compact Markdown table."""
    results_by_id = {result["id"]: result for result in detailed}
    lines = [
        "# End-to-End Evaluation Results",
        "",
        "Expected results come from the evaluation dataset. Actual results below "
        "are measured by the current run.",
        "",
        "| Test | Expected result | Actual result | Status |",
        "| --- | --- | --- | --- |",
    ]

    for item in questions:
        result = results_by_id[item["id"]]
        expected = item.get("expected_answer") or "Abstain"
        actual = result.get("actual_answer", "")
        status = "Pass" if result.get("status") == "PASS" else "Fail"
        test = f"{item['id']}: {item['question']}"
        lines.append(
            "| "
            + " | ".join(
                (
                    _markdown_cell(test, 120),
                    _markdown_cell(expected),
                    _markdown_cell(actual),
                    status,
                )
            )
            + " |"
        )
    return "\n".join(lines)


def evaluate_retrieval(questions, top_k=4, use_category_filter=True, retrieval_mode="semantic"):
    """Evaluate retrieval metrics independently of the LLM."""
    answerable = [q for q in questions if q.get("answerable", True)]
    precisions = []
    recalls = []
    reciprocal_ranks = []
    source_hits = 0

    for item in answerable:
        expected_sources = item.get("expected_sources_all") or [item["expected_source"]]
        expected_sources = [s for s in expected_sources if s]

        hits = retrieve_chunks(
            item["question"],
            top_k=top_k,
            use_category_filter=use_category_filter,
            retrieval_mode=retrieval_mode,
        )

        if not hits:
            precisions.append(0.0)
            recalls.append(0.0)
            reciprocal_ranks.append(0.0)
            continue

        retrieved_sources = [h["metadata"].get("source", "") for h in hits]
        relevant_count = sum(1 for src in retrieved_sources if src in expected_sources)
        precision_at_k = relevant_count / len(hits)

        matched_unique = sum(1 for src in expected_sources if src in retrieved_sources)
        recall_at_k = matched_unique / len(expected_sources)

        if recall_at_k == 1.0:
            source_hits += 1

        # Rank of the first relevant chunk (1-indexed)
        rr = 0.0
        for idx, src in enumerate(retrieved_sources, start=1):
            if src in expected_sources:
                rr = 1.0 / idx
                break

        precisions.append(precision_at_k)
        recalls.append(recall_at_k)
        reciprocal_ranks.append(rr)

    total = len(answerable) or 1
    return {
        "top_k": top_k,
        "use_category_filter": use_category_filter,
        "total_answerable_questions": len(answerable),
        "precision_at_k": round(sum(precisions) / total, 3),
        "recall_at_k": round(sum(recalls) / total, 3),
        "mrr": round(sum(reciprocal_ranks) / total, 3),
        "source_hit_rate": round(source_hits / total, 3),
    }


def evaluate_end_to_end(questions, top_k=4, use_category_filter=True, retrieval_mode="semantic"):
    """Run full RAG (retrieval + OpenAI LLM) and score correctness & abstentions."""
    detailed = []
    correct_count = 0
    citation_correct_count = 0
    answerable_count = 0
    abstention_pass_count = 0
    unanswerable_count = 0

    for item in questions:
        question = item["question"]
        answerable = item.get("answerable", True)
        expected_sources = item.get("expected_sources_all") or (
            [item["expected_source"]] if item.get("expected_source") else []
        )
        key_terms = item.get("key_terms", [])

        hits = retrieve_chunks(
            question,
            top_k=top_k,
            use_category_filter=use_category_filter,
            retrieval_mode=retrieval_mode,
        )
        llm_result = generate_grounded_answer(question, hits)
        # Small pause helps avoid free-tier burst limits during bulk evaluation
        time.sleep(0.5)
        answer = llm_result["answer"]
        grounded = llm_result["grounded"]
        citations = build_citations(hits) if grounded else []
        cited_docs = [c["document"] for c in citations]

        if not answerable:
            unanswerable_count += 1
            passed = (not grounded) or is_abstention_response(answer)
            if passed:
                abstention_pass_count += 1
            detailed.append(
                {
                    "id": item["id"],
                    "question": question,
                    "type": item["type"],
                    "status": "PASS" if passed else "FAIL",
                    "expected": "Abstain",
                    "actual_answer": answer,
                    "cited_sources": cited_docs,
                }
            )
            continue

        answerable_count += 1
        lowered_answer = answer.lower()
        terms_found = [t for t in key_terms if t.lower() in lowered_answer]
        answer_ok = len(terms_found) == len(key_terms)
        citation_ok = all(src in cited_docs for src in expected_sources)

        if answer_ok:
            correct_count += 1
        if citation_ok:
            citation_correct_count += 1

        detailed.append(
            {
                "id": item["id"],
                "question": question,
                "type": item["type"],
                "status": "PASS" if (answer_ok and citation_ok) else "FAIL",
                "terms_matched": f"{len(terms_found)}/{len(key_terms)}",
                "citation_ok": citation_ok,
                "expected_sources": expected_sources,
                "cited_sources": cited_docs,
                "actual_answer": answer,
            }
        )

    summary = {
        "answer_correctness": round(correct_count / (answerable_count or 1), 3),
        "citation_accuracy": round(citation_correct_count / (answerable_count or 1), 3),
        "abstention_accuracy": round(abstention_pass_count / (unanswerable_count or 1), 3),
        "hallucination_rate": round(1 - (abstention_pass_count / (unanswerable_count or 1)), 3),
    }
    return summary, detailed


def main():
    parser = argparse.ArgumentParser(description="Evaluate the FinBase RAG pipeline.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve.")
    parser.add_argument("--no-filter", action="store_true", help="Disable metadata category filtering.")
    parser.add_argument(
        "--mode",
        choices=["semantic", "hybrid"],
        default="semantic",
        help="Retrieval mode for normal and end-to-end evaluation.",
    )
    parser.add_argument("--with-llm", action="store_true", help="Also evaluate LLM generated answers.")
    parser.add_argument("--compare", action="store_true", help="Compare multiple retrieval configs.")
    args = parser.parse_args()

    if get_store_count() == 0:
        print("ERROR: Vector store is empty! Add the 6 PDFs to backend/data/ and run:")
        print("  python -m app.services.vector_store")
        return

    questions = load_questions()
    print(f"Loaded {len(questions)} evaluation questions from {QUESTIONS_FILE.name}")

    report = {}

    if args.compare:
        configs = [
            (3, True, "semantic"),
            (4, True, "semantic"),
            (5, True, "semantic"),
            (4, False, "semantic"),
            (4, True, "hybrid"),
        ]
        comparison = []
        print("\n--- Retrieval Configuration Comparison ---")
        print(f"{'Mode':<9} {'Top-K':<7} {'Filter':<8} {'P@K':<8} {'R@K':<8} {'MRR':<8} {'HitRate':<8}")
        for k, use_filter, mode in configs:
            metrics = evaluate_retrieval(
                questions,
                top_k=k,
                use_category_filter=use_filter,
                retrieval_mode=mode,
            )
            metrics["retrieval_mode"] = mode
            comparison.append(metrics)
            print(
                f"{mode:<9} {k:<7} {str(use_filter):<8} "
                f"{metrics['precision_at_k']:<8} {metrics['recall_at_k']:<8} "
                f"{metrics['mrr']:<8} {metrics['source_hit_rate']:<8}"
            )
        report["comparison"] = comparison
    else:
        retrieval_metrics = evaluate_retrieval(
            questions,
            top_k=args.top_k,
            use_category_filter=not args.no_filter,
            retrieval_mode=args.mode,
        )
        print("\n--- Retrieval Metrics ---")
        for key, value in retrieval_metrics.items():
            print(f"  {key}: {value}")
        report["retrieval"] = retrieval_metrics

    if args.with_llm:
        print("\n--- End-to-End LLM Evaluation ---")
        e2e_summary, e2e_details = evaluate_end_to_end(
            questions,
            top_k=args.top_k,
            use_category_filter=not args.no_filter,
            retrieval_mode=args.mode,
        )
        for key, value in e2e_summary.items():
            print(f"  {key}: {value}")
        report["end_to_end_summary"] = e2e_summary
        report["end_to_end_details"] = e2e_details
        table = render_results_table(questions, e2e_details)
        with open(TABLE_FILE, "w", encoding="utf-8") as file:
            file.write(table + "\n")
        print("\n" + table)
        print(f"\nSaved end-to-end results table to: {TABLE_FILE}")

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    print(f"\nSaved evaluation results to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
