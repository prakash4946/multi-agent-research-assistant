"""Deterministic planner / researcher / writer agents. No LLM is used.

Each agent is an explicit component with a narrow interface, mirroring how an
LLM-backed system would be structured:

- ``Planner.plan(question) -> list[SubQuery]``  (LLM swap-in: prompt a model
  to decompose; here: entity/aspect lexicon matching)
- ``Researcher.search(subquery) -> list[Evidence]`` via a ``search_corpus``
  tool over the local corpus, with a tool-call log
  (LLM swap-in: model emits tool calls; here: one call per subquery)
- ``Writer.write(question, evidence) -> Answer`` extractive synthesis where
  every sentence carries a ``[doc_id]`` citation
  (LLM swap-in: model writes prose grounded in the same evidence objects)

Keeping evidence/citations as structured data (not just text) is what makes
citation coverage and completeness measurable in ``evaluate.py``.
"""
from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field

from .corpus import ASPECTS, ENTITIES, Document

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "and", "or", "of", "on", "how", "what", "do", "does",
        "compare", "compares", "tradeoffs", "have", "with", "is", "are"}
MAX_K = 50
MAX_SUBQUERIES = 24
MAX_SENTENCES_PER_SUBQUERY = 5
MAX_TOOL_CALL_LOG = 100
MAX_LOGGED_QUERY_CHARS = 200
MAX_QUESTION_CHARS = 10_000


def _clamp(value: int, lo: int, hi: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return max(lo, min(value, hi))


ASPECT_SYNONYMS = {
    "cost": {"cost", "price", "expense", "cheap", "expensive"},
    "efficiency": {"efficiency", "efficient", "performance", "output"},
    "risk": {"risk", "risks", "challenge", "challenges", "limitation", "danger"},
}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass(frozen=True)
class SubQuery:
    entity: str | None
    aspect: str | None
    text: str


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    sentence: str
    score: float
    entity: str | None
    aspect: str | None
    subquery: str


@dataclass
class Answer:
    question: str
    sentences: list[str]           # rendered, each ending with [doc_id]
    citations: list[str]           # doc_ids in order of appearance
    evidence: list[Evidence]
    tool_calls: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


class Planner:
    """Decompose a question into (entity x aspect) subqueries."""

    def plan(self, question: str) -> list[SubQuery]:
        if not isinstance(question, str) or len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be text of at most {MAX_QUESTION_CHARS} characters")
        lowered = question.lower()
        entities = [e for e in ENTITIES if e in lowered]
        words = set(tokens(question))
        aspects = [a for a in ASPECTS if words & ASPECT_SYNONYMS[a]]
        if not entities or not aspects:
            return [SubQuery(None, None, question)]
        subqueries = [SubQuery(e, a, f"{e} {a}") for e in entities for a in aspects]
        return subqueries[:MAX_SUBQUERIES]


class Researcher:
    """Tool-using retrieval over the local corpus (TF-IDF cosine by hand)."""

    def __init__(self, corpus: list[Document]):
        self.corpus = corpus
        # Bounded ring buffer: a long-lived researcher must not retain an
        # ever-growing log (or unbounded raw user queries) in memory.
        self.tool_calls: deque[dict] = deque(maxlen=MAX_TOOL_CALL_LOG)
        self._request_log: list[dict] | None = None
        df: Counter[str] = Counter()
        self._doc_tokens = [tokens(f"{d.title} {d.text}") for d in corpus]
        for toks in self._doc_tokens:
            df.update(set(toks))
        n = len(corpus)
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}

    def _score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        counts = Counter(doc_tokens)
        return sum(self._idf.get(t, 1.0) * (1 + math.log(counts[t]))
                   for t in set(query_tokens) if counts[t])

    def begin_request(self) -> list[dict]:
        """Start a request-local tool-call log (returned to the caller)."""
        self._request_log = []
        return self._request_log

    def end_request(self) -> None:
        self._request_log = None

    def search_corpus(self, query: str, k: int = 3) -> list[tuple[Document, float]]:
        """The researcher's one tool. Every call is logged (bounded)."""
        if not isinstance(query, str) or len(query) > MAX_QUESTION_CHARS:
            raise ValueError(f"query must be text of at most {MAX_QUESTION_CHARS} characters")
        k = _clamp(k, 1, MAX_K, "k")
        q = tokens(query)
        scored = sorted(((doc, self._score(q, toks))
                         for doc, toks in zip(self.corpus, self._doc_tokens)),
                        key=lambda x: -x[1])
        result = [(d, s) for d, s in scored[:k] if s > 0]
        entry = {"tool": "search_corpus",
                 "query": query[:MAX_LOGGED_QUERY_CHARS],
                 "returned": [d.doc_id for d, _ in result]}
        self.tool_calls.append(entry)
        if self._request_log is not None:
            self._request_log.append(entry)
        return result

    def research(self, subqueries: list[SubQuery],
                 sentences_per_subquery: int = 1) -> list[Evidence]:
        sentences_per_subquery = _clamp(
            sentences_per_subquery, 1, MAX_SENTENCES_PER_SUBQUERY,
            "sentences_per_subquery")
        evidence: list[Evidence] = []
        for sub in list(subqueries)[:MAX_SUBQUERIES]:
            hits = self.search_corpus(sub.text, k=3)
            if not hits:
                continue
            doc, score = hits[0]
            # Pick the sentence(s) in the top doc best matching the subquery.
            q = set(tokens(sub.text))
            ranked = sorted(doc.sentences,
                            key=lambda s: -len(q & set(tokens(s))))
            for sentence in ranked[:sentences_per_subquery]:
                evidence.append(Evidence(doc.doc_id, sentence, round(score, 4),
                                         doc.entity, doc.aspect, sub.text))
        return evidence


class Writer:
    """Extractive synthesis: one cited sentence per piece of evidence.

    Deduplicates identical sentences; never writes a sentence without a
    citation, so unsupported-claim rate is 0 by construction (the evaluator
    still checks citation *validity* separately).
    """

    def write(self, question: str, evidence: list[Evidence],
              tool_calls: list[dict] | None = None) -> Answer:
        seen: set[str] = set()
        sentences, citations, kept = [], [], []
        for ev in evidence:
            if ev.sentence in seen:
                continue
            seen.add(ev.sentence)
            sentences.append(f"{ev.sentence} [{ev.doc_id}]")
            citations.append(ev.doc_id)
            kept.append(ev)
        return Answer(question, sentences, citations, kept, tool_calls or [])


class ResearchAssistant:
    """Planner -> Researcher -> Writer pipeline."""

    def __init__(self, corpus: list[Document]):
        self.planner = Planner()
        self.researcher = Researcher(corpus)
        self.writer = Writer()

    def answer(self, question: str) -> Answer:
        subqueries = self.planner.plan(question)
        log = self.researcher.begin_request()
        try:
            evidence = self.researcher.research(subqueries)
        finally:
            self.researcher.end_request()
        return self.writer.write(question, evidence, log)

    def answer_baseline(self, question: str) -> Answer:
        """No-planner baseline: one search with the raw question, top-3 docs."""
        log = self.researcher.begin_request()
        try:
            hits = self.researcher.search_corpus(question, k=3)
        finally:
            self.researcher.end_request()
        evidence = [Evidence(d.doc_id, d.sentences[0], round(s, 4),
                             d.entity, d.aspect, question) for d, s in hits]
        return self.writer.write(question, evidence, log)
