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



class TestSecurityBounds(unittest.TestCase):
    def setUp(self):
        self.corpus = build_corpus()
        self.assistant = ResearchAssistant(self.corpus)

    def test_search_k_is_clamped(self):
        researcher = self.assistant.researcher
        self.assertLessEqual(len(researcher.search_corpus("solar cost", k=10**9)), 50)
        self.assertEqual(len(researcher.search_corpus("solar cost", k=0)), 1)
        self.assertEqual(len(researcher.search_corpus("solar cost", k=-3)), 1)

    def test_tool_call_log_is_bounded_and_queries_truncated(self):
        researcher = self.assistant.researcher
        for _ in range(150):
            researcher.search_corpus("solar cost " + "x" * 500)
        self.assertLessEqual(len(researcher.tool_calls), 100)
        self.assertTrue(all(len(c["query"]) <= 200
                            for c in researcher.tool_calls))

    def test_subquery_count_is_capped(self):
        from src.agents import SubQuery
        subs = [SubQuery("solar", "cost", "solar cost")] * 200
        evidence = self.assistant.researcher.research(subs)
        self.assertLessEqual(len(evidence), 24)

    def test_request_log_is_per_request_after_many_calls(self):
        for _ in range(120):
            self.assistant.researcher.search_corpus("solar cost")
        answer = self.assistant.answer("Compare solar and wind on cost and risk.")
        self.assertEqual(len(answer.tool_calls), 4)

if __name__ == "__main__":
    unittest.main()
