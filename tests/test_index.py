import json
import unittest

from semantic_chapters import (
    ChapterIndex,
    Document,
    IndexSettings,
    Passage,
    build_index,
)

DOCUMENT = Document(
    document_id="report", source_language="Italian", output_language="English",
    document_category="technical report",
)
SETTINGS = IndexSettings(
    chapter_count=2, min_size=2, max_size=2, keyword_limit=2, chunks_per_keyword=1,
)
PASSAGES = (
    Passage(chunk_id="durability-method", text="Metodologia della prova di durata.", embedding=(1, 0, 0)),
    Passage(chunk_id="invoice", text="La fattura indica il totale da pagare.", embedding=(0, 1, 0)),
    Passage(chunk_id="durability-result", text="Il campione ha resistito a 40 cicli.", embedding=(1, 0, 0.3)),
    Passage(chunk_id="vat", text="Il totale comprende IVA.", embedding=(0, 1, 0.3)),
)
RESPONSES = (
    {"title": "Durability", "summary": "The sample withstood 40 cycles."},
    {"keywords": ["test method", "40 cycles"]},
    {"title": "Billing", "summary": "The invoice total includes VAT."},
    {"keywords": ["VAT"]},
)
VECTORS = {
    "The sample withstood 40 cycles.": [1, 0, 0.13],
    "test method": [1, 0, 0],
    "40 cycles": [1, 0, 0.3],
    "The invoice total includes VAT.": [0, 1, 0.17],
    "VAT": [0, 1, 0.3],
}


class ChapterIndexTest(unittest.TestCase):
    def setUp(self):
        self.prompts = []
        self.embedding_batches = []
        self.responses = iter(RESPONSES)

    def generate(self, prompt):
        self.prompts.append(prompt)
        return json.dumps(next(self.responses))

    def embed(self, texts):
        self.embedding_batches.append(texts)
        return [VECTORS[text] for text in texts]

    def build(self):
        return build_index(
            PASSAGES, document=DOCUMENT, settings=SETTINGS, embedding_model="test-encoder",
            generate=self.generate, embed=self.embed,
        )

    def test_build_uses_cluster_sources_and_extracts_keywords_from_summary(self):
        index = self.build()
        first, second = index.chapters
        self.assertEqual(first.chunk_ids, ("durability-method", "durability-result"))
        self.assertEqual(second.chunk_ids, ("invoice", "vat"))
        self.assertEqual(first.keywords[0].chunk_ids, ("durability-method",))
        self.assertEqual(first.keywords[1].chunk_ids, ("durability-result",))
        self.assertEqual(second.keywords[0].chunk_ids, ("vat",))
        self.assertIn(PASSAGES[0].text, self.prompts[0])
        self.assertIn(PASSAGES[2].text, self.prompts[0])
        self.assertNotIn(PASSAGES[1].text, self.prompts[0])
        self.assertIn(first.summary, self.prompts[1])
        self.assertNotIn(PASSAGES[0].text, self.prompts[1])
        self.assertEqual(self.embedding_batches[0], [first.summary, "test method", "40 cycles"])
        for prompt in self.prompts:
            self.assertIn("Source language: Italian", prompt)
            self.assertIn("Output language: English", prompt)
            self.assertIn("Document category: technical report", prompt)

    def test_round_trip_and_search_return_the_summary_source_chunks(self):
        index = ChapterIndex.model_validate_json(self.build().model_dump_json())
        matches = index.search_summaries((0, 1, 0.17), embedding_model="test-encoder", limit=1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].chapter.title, "Billing")
        self.assertEqual(matches[0].chapter.chunk_ids, ("invoice", "vat"))
        self.assertAlmostEqual(matches[0].score, 1.0)

    def test_index_rejects_keyword_references_outside_the_chapter(self):
        payload = self.build().model_dump(mode="json")
        payload["chapters"][0]["keywords"][0]["chunk_ids"] = ["invoice"]
        with self.assertRaisesRegex(ValueError, "members of its chapter"):
            ChapterIndex.model_validate(payload)

    def test_search_rejects_a_different_embedding_model_and_dimension(self):
        index = self.build()
        with self.assertRaisesRegex(ValueError, "same model"):
            index.search_summaries((0, 1, 0.17), embedding_model="another-encoder", limit=1)
        with self.assertRaisesRegex(ValueError, "same dimension"):
            index.search_summaries((0, 1), embedding_model="test-encoder", limit=1)

    def test_invalid_summary_fails_before_embedding_or_index_creation(self):
        self.responses = iter([{"title": "Durability"}])
        with self.assertRaisesRegex(ValueError, "chapter 1"):
            self.build()
        self.assertEqual(self.embedding_batches, [])

    def test_invalid_keyword_limit_fails_before_embedding(self):
        self.responses = iter([RESPONSES[0], {"keywords": ["one", "two", "three"]}])
        with self.assertRaisesRegex(ValueError, "exceeds the requested limit"):
            self.build()
        self.assertEqual(self.embedding_batches, [])

    def test_mismatched_embedding_dimension_fails_before_returning_an_index(self):
        def wrong_embed(texts):
            return [(1, 0) for _ in texts]

        with self.assertRaisesRegex(ValueError, "source embedding dimension"):
            build_index(
                PASSAGES, document=DOCUMENT, settings=SETTINGS, embedding_model="test-encoder",
                generate=self.generate, embed=wrong_embed,
            )


if __name__ == "__main__":
    unittest.main()
