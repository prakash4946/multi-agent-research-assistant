"""Answer evaluation: citation coverage/validity and facet completeness."""
from __future__ import annotations

import re

from .agents import Answer, tokens
from .corpus import Document, Question

_CITATION = re.compile(r"\[([a-z0-9\-]+)\]\s*$")


def citation_coverage(answer: Answer) -> float:
    """Fraction of answer sentences carrying a citation marker."""
    if not answer.sentences:
        return 0.0
    cited = sum(1 for s in answer.sentences if _CITATION.search(s))
    return cited / len(answer.sentences)


def citation_validity(answer: Answer, corpus: list[Document]) -> float:
    """Fraction of citations whose doc actually contains the sentence."""
    by_id = {d.doc_id: d for d in corpus}
    if not answer.evidence:
        return 0.0
    valid = sum(1 for ev in answer.evidence
                if ev.doc_id in by_id and ev.sentence in by_id[ev.doc_id].sentences)
    return valid / len(answer.evidence)


def facet_completeness(answer: Answer, question: Question) -> float:
    """Fraction of expected (entity, aspect) facets covered by evidence."""
    covered = {(ev.entity, ev.aspect) for ev in answer.evidence}
    return len(covered & question.expected_facets) / len(question.expected_facets)


def keyword_coverage(answer: Answer, question: Question) -> float:
    """Fraction of expected facet keywords present in the answer text."""
    words = set(tokens(answer.text))
    needed = {w for facet in question.expected_facets for w in facet}
    # entity names may be multi-word ("battery storage"); check per word
    needed_words = {w for name in needed for w in name.split()}
    return len(needed_words & words) / len(needed_words) if needed_words else 0.0


def evaluate_answers(answers: list[Answer], questions: list[Question],
                     corpus: list[Document]) -> dict[str, float]:
    n = len(questions)
    mean = lambda fn: round(sum(fn(a, q) for a, q in zip(answers, questions)) / n, 4)
    return {
        "citation_coverage": mean(lambda a, q: citation_coverage(a)),
        "citation_validity": mean(lambda a, q: citation_validity(a, corpus)),
        "facet_completeness": mean(facet_completeness),
        "keyword_coverage": mean(keyword_coverage),
        "mean_tool_calls": round(sum(len(a.tool_calls) for a in answers) / n, 4),
        "mean_sentences": round(sum(len(a.sentences) for a in answers) / n, 4),
    }
