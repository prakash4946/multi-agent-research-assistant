# multi-agent-research-assistant

Planner / researcher / writer agents as explicit deterministic components
over a local synthetic corpus, with tool-use logging and citation tracking.
**No LLM is used** — the point is the architecture and its evaluation; the
README marks exactly where an LLM would swap in.

## Problem

Research assistants fail in two measurable ways: incomplete answers (some
part of the question never researched) and unsupported claims (sentences
with no source). Decomposing the question into subqueries and keeping
evidence as structured, cited objects makes both failure modes measurable.

## Approach

- **Corpus (synthetic, invented):** 15 documents — 4 energy technologies x
  3 aspects (cost/efficiency/risk) plus 3 distractors. Figures are made up
  and must not be cited as real facts. Each doc covers one (entity, aspect)
  facet, giving ground truth for completeness. 6 evaluation questions.
- **Planner** (`src/agents.py`): entity/aspect lexicon matching (with aspect
  synonyms: "challenges" -> risk) decomposes a question into entity x aspect
  subqueries. *LLM swap-in:* prompt a model to emit the same `SubQuery` list.
- **Researcher:** one tool, `search_corpus(query, k)` (hand-rolled TF-IDF),
  called once per subquery; every call is logged with its returned doc ids.
  *LLM swap-in:* model-generated tool calls against the same tool.
- **Writer:** extractive synthesis — best-matching sentence per subquery,
  deduplicated, each rendered with a `[doc_id]` citation. *LLM swap-in:*
  prose generation grounded in the same `Evidence` objects, keeping the
  citation contract.
- **Evaluation** (`src/evaluate.py`): citation coverage (sentences with a
  citation), citation validity (cited doc really contains the sentence),
  facet completeness (expected facets covered), keyword coverage. Compared
  against a no-planner baseline (single raw-question search, top-3 docs).

## How to run

```bash
python3 demo.py                              # writes results.json (stdlib only)
python3 -m unittest discover -s tests -v
```

## Actual results (from `python3 demo.py`, see `results.json`)

| system | facet completeness | citation coverage | citation validity | tool calls/question |
|---|---|---|---|---|
| planner pipeline | **1.0000** | 1.0000 | 1.0000 | 3.33 |
| no-planner baseline | 0.8750 | 1.0000 | 1.0000 | 1.00 |

The planner's win is exactly where expected: multi-facet questions where a
single top-3 search cannot cover every facet (e.g. the 6-facet question,
where the baseline caps at 0.5). The cost is 3.3x more retrieval calls.
Citation coverage/validity are 1.0 by construction for an extractive writer
— they are regression guards for a future generative writer, not a
surprising result.

Example answer: "Solar installation cost fell to 900 credits per kilowatt in
the synthetic dataset. [solar-cost] Solar risk includes intermittency ...
[solar-risk] Wind turbine cost is 1300 credits ... [wind-cost] ..."

## Limitations

- Tiny synthetic corpus with clean facet structure; real corpora have
  overlapping, contradictory, and multi-facet documents, and retrieval will
  not be perfect.
- Planner only understands its lexicon (4 entities, 3 aspects + synonyms);
  open-domain questions fall back to a single subquery.
- Extractive answers are accurate but stilted; no cross-document reasoning,
  comparison arithmetic, or contradiction handling.
