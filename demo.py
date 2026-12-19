"""Run: python3 demo.py -> planner pipeline vs no-planner baseline.

Writes results.json. No LLM or network is used anywhere.
"""
import json
from pathlib import Path

from src.agents import ResearchAssistant
from src.corpus import QUESTIONS, build_corpus
from src.evaluate import evaluate_answers, facet_completeness


def main() -> None:
    corpus = build_corpus()
    assistant = ResearchAssistant(corpus)

    planned = [assistant.answer(q.text) for q in QUESTIONS]
    baseline = [assistant.answer_baseline(q.text) for q in QUESTIONS]

    results = {
        "data": "synthetic invented corpus; figures are made up, not real-world facts",
        "llm_used": False,
        "n_documents": len(corpus), "n_questions": len(QUESTIONS),
        "planner_pipeline": evaluate_answers(planned, QUESTIONS, corpus),
        "no_planner_baseline": evaluate_answers(baseline, QUESTIONS, corpus),
        "per_question": [
            {"question": q.text, "expected_facets": sorted(map(list, q.expected_facets)),
             "planner_completeness": round(facet_completeness(p, q), 4),
             "baseline_completeness": round(facet_completeness(b, q), 4),
             "planner_citations": p.citations, "baseline_citations": b.citations}
            for q, p, b in zip(QUESTIONS, planned, baseline)],
        "example_answer": {"question": planned[0].question, "answer": planned[0].text,
                           "tool_calls": planned[0].tool_calls},
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    for name in ("planner_pipeline", "no_planner_baseline"):
        m = results[name]
        print(f"{name:22s} completeness={m['facet_completeness']:.4f} "
              f"citation_coverage={m['citation_coverage']:.4f} "
              f"validity={m['citation_validity']:.4f} tool_calls/q={m['mean_tool_calls']}")
    print("\nexample Q:", planned[0].question)
    print("example A:", planned[0].text)


if __name__ == "__main__":
    main()
