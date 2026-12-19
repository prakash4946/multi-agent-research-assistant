import unittest

from src.agents import Planner, ResearchAssistant, Writer, Evidence
from src.corpus import QUESTIONS, build_corpus
from src.evaluate import citation_coverage, citation_validity, facet_completeness


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.corpus = build_corpus()
        self.assistant = ResearchAssistant(self.corpus)

    def test_planner_decomposes_entities_x_aspects(self):
        subs = Planner().plan("Compare solar and wind on cost and risk.")
        self.assertEqual({(s.entity, s.aspect) for s in subs},
                         {("solar", "cost"), ("solar", "risk"),
                          ("wind", "cost"), ("wind", "risk")})

    def test_planner_understands_synonyms_and_fallback(self):
        subs = Planner().plan("What are the challenges of hydro?")
        self.assertEqual([(s.entity, s.aspect) for s in subs], [("hydro", "risk")])
        fallback = Planner().plan("Tell me something interesting.")
        self.assertEqual(len(fallback), 1)
        self.assertIsNone(fallback[0].entity)

    def test_every_sentence_is_cited_and_valid(self):
        for q in QUESTIONS:
            answer = self.assistant.answer(q.text)
            self.assertEqual(citation_coverage(answer), 1.0, q.text)
            self.assertEqual(citation_validity(answer, self.corpus), 1.0, q.text)
            self.assertEqual(len(answer.citations), len(answer.sentences))

    def test_planner_pipeline_covers_all_facets(self):
        for q in QUESTIONS:
            self.assertEqual(facet_completeness(self.assistant.answer(q.text), q),
                             1.0, q.text)

    def test_tool_calls_are_logged_per_subquery(self):
        answer = self.assistant.answer("Compare solar and wind on cost and risk.")
        self.assertEqual(len(answer.tool_calls), 4)
        self.assertTrue(all(c["tool"] == "search_corpus" for c in answer.tool_calls))

    def test_writer_deduplicates_evidence(self):
        ev = Evidence("solar-cost", "Solar cost fell.", 1.0, "solar", "cost", "solar cost")
        answer = Writer().write("q", [ev, ev])
        self.assertEqual(len(answer.sentences), 1)

    def test_baseline_uses_one_tool_call(self):
        answer = self.assistant.answer_baseline(QUESTIONS[0].text)
        self.assertEqual(len(answer.tool_calls), 1)


if __name__ == "__main__":
    unittest.main()
