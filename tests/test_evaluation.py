import tempfile
import unittest
from pathlib import Path

from test_index import DOCUMENT, PASSAGES, SETTINGS, Provider

from semantic_chapters import Question, TopicIndex, build_index, evaluate

QUESTIONS = (
    Question(question="How many cycles did the sample withstand?", chunk_ids=("result",)),
    Question(question="Does the invoice include VAT?", chunk_ids=("vat",)),
    Question(question="Which month does the invoice cover?", chunk_ids=("invoice",)),
)
QUERIES = ((1, 0, .3), (0, 1, .3), (1, 0, .3))


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.index = build_index(
            PASSAGES, document=DOCUMENT, settings=SETTINGS, runtime=Provider().runtime(),
            checkpoint=Path(directory.name) / "build.sqlite",
        )

    def assertMeasures(self, measured, expected):
        self.assertEqual(measured.keys(), expected.keys())
        for name, value in expected.items():
            self.assertAlmostEqual(measured[name], value, places=4, msg=name)

    def test_topics_and_passages_are_ranked_by_where_the_answer_first_appears(self):
        result = evaluate(self.index, QUESTIONS, QUERIES, passages=PASSAGES)
        self.assertEqual(result["questions"], 3)
        self.assertMeasures(
            result["methods"]["topics_by_section"],
            {"hit@1": .6667, "hit@3": 1.0, "mrr": .8333, "chunks_in_first": 2.0, "holds_most": .6667},
        )
        self.assertMeasures(
            result["methods"]["passages"], {"hit@1": .6667, "hit@3": .6667, "mrr": .75, "chunks_in_first": 1.0},
        )
        self.assertEqual(
            result["thresholds"],
            [{"min_score": score, "answered": 3, "correct": 2} for score in (.3, .35, .4, .45, .5, .55, .6, .65, .7)],
        )
        self.assertMeasures(
            result["methods"]["claims"], {"hit@1": .3333, "hit@3": 1.0, "mrr": .6111, "chunks_in_first": 1.0},
        )
        self.assertMeasures(
            result["methods"]["topics_by_claim"],
            {"hit@1": .6667, "hit@3": 1.0, "mrr": .8333, "chunks_in_first": 2.0, "holds_most": .6667},
        )
        self.assertEqual(result["methods"]["topics_by_both"], result["methods"]["topics_by_claim"])
        self.assertNotIn("passages", evaluate(self.index, QUESTIONS, QUERIES)["methods"])

    def test_a_theme_is_found_by_the_topic_holding_most_of_its_passages(self):
        theme = Question(question="What does the report say about invoices?", chunk_ids=("result", "invoice", "vat"))
        measured = evaluate(self.index, (theme,), ((1, 0, .3),))["methods"]["topics_by_section"]
        self.assertEqual((measured["hit@1"], measured["holds_most"]), (1.0, 0.0))

    def test_a_question_whose_answer_the_index_does_not_hold_is_named(self):
        questions = (*QUESTIONS[:1], Question(question="Where?", chunk_ids=("vat", "elsewhere")))
        with self.assertRaisesRegex(ValueError, "question 2 names chunk IDs the index does not hold: elsewhere"):
            evaluate(self.index, questions, QUERIES[:2])
        with self.assertRaisesRegex(ValueError, "question 2 names chunk IDs the passages do not hold: vat"):
            evaluate(self.index, QUESTIONS[:2], QUERIES[:2], passages=PASSAGES[:3])
        with self.assertRaisesRegex(ValueError, "one query embedding for each question"):
            evaluate(self.index, QUESTIONS, QUERIES[:2])
        with self.assertRaisesRegex(ValueError, "dimension"):
            evaluate(self.index, QUESTIONS, ((1, 0),) * 3)
        self.assertIsInstance(TopicIndex.model_validate_json(self.index.model_dump_json()), TopicIndex)
