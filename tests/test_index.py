import json
import sqlite3
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from semantic_chapters import (
    Document,
    IndexSettings,
    Passage,
    Runtime,
    TopicIndex,
    build_index,
)

DOCUMENT = Document(
    document_id=" report ", source_language="Italian", output_language="English",
    document_category="technical report",
)
SETTINGS = IndexSettings(
    max_topics=2, keyword_limit=2, chunks_per_keyword=1, max_attempts=3,
    context_window=1024, max_output_tokens=128, embedding_context_window=1024,
)
PASSAGES = (
    Passage(chunk_id=" method ", text="Method and test setup.", embedding=(1, 0, 0)),
    Passage(chunk_id="invoice", text="The invoice covers April.", embedding=(0, 1, 0)),
    Passage(chunk_id="result", text="The sample withstood 40 cycles.", embedding=(1, 0, .3)),
    Passage(chunk_id="vat", text="The invoice includes VAT.", embedding=(0, 1, .3)),
)


def _source(prompt: str) -> list[dict]:
    return json.loads(prompt.split("Source passages as JSON:\n")[1])


class Provider:
    def __init__(self):
        self.events = Counter()
        self.requests = defaultdict(list)
        self.overrides = defaultdict(list)
        self.embedding_inputs = []

    def generate(self, request):
        self.events[request.task] += 1
        self.requests[request.task].append(request)
        if self.overrides[request.task]:
            response = self.overrides[request.task].pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        if request.task == "summary":
            passages = _source(request.prompt)
            excerpts = [
                (p["chunk_id"], p["text"].split(". ", 1)[0] + "." if ". " in p["text"] else p["text"])
                for p in passages
            ]
            return json.dumps({
                "title": "Endurance protocol" if any(p["chunk_id"] in {" method ", "result"} for p in passages)
                else "Invoice aggregate",
                "claims": [
                    {"text": excerpt, "evidence": [{"chunk_id": item, "quote": excerpt}]}
                    for item, excerpt in excerpts
                ],
            })
        if request.task == "verification":
            return '{"title_supported": true, "unsupported_claims": []}'
        return '{"keywords": ["stress test"]}' if "Endurance protocol" in request.prompt else '{"keywords": ["VAT"]}'

    def embed(self, texts):
        self.embedding_inputs.extend(texts)
        return [[0, 1, .3] if "VAT" in text else [1, 0, .3] for text in texts]

    def count(self, request):
        return len(request.prompt.split())

    def runtime(self):
        return Runtime(" writer ", " verifier ", " encoder ", self.generate, self.embed, self.count, len)


class TopicIndexTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.checkpoint = Path(directory.name) / "build.sqlite"
        self.provider = Provider()

    def build(self, settings=SETTINGS):
        return build_index(
            PASSAGES, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(),
            checkpoint=self.checkpoint,
        )

    def rows(self):
        with closing(sqlite3.connect(self.checkpoint)) as database:
            return dict(database.execute("SELECT key, payload FROM stages").fetchall())

    def test_summary_search_preserves_opaque_ids_and_canonicalizes_model_names(self):
        index = TopicIndex.model_validate_json(self.build().model_dump_json())
        result = index.search_summaries((1, 0, .3), embedding_model=" encoder ", limit=3, min_score=.5)
        self.assertEqual(len(result), 1)
        self.assertEqual(index.document.document_id, " report ")
        self.assertEqual(result[0].topic.chunk_ids, (" method ", "result"))
        self.assertEqual(result[0].topic.sections[0].summary.claims[0].evidence[0].chunk_id, " method ")
        self.assertIn("Endurance protocol", self.provider.embedding_inputs[0])
        self.assertIn("stress test", self.provider.embedding_inputs[0])
        self.assertEqual(result[0].topic.sections[0].keywords[0].chunk_ids, ("result",))
        self.assertNotIn("embedding", result[0].topic.sections[0].keywords[0].model_dump())
        self.assertEqual(index.search_summaries((0, 0, 1), embedding_model="encoder", limit=3, min_score=.9), [])
        for request in self.provider.requests["verification"]:
            self.assertEqual(request.model, "verifier")
            self.assertIn("technical report", request.prompt)

    def test_fenced_json_is_normalized_and_invalid_keywords_are_retried(self):
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"], "extra": true}',
            '{"keywords": ["Stress test", "stress test"]}',
            '```json\n{"keywords": ["stress test"]}\n```',
        ]
        index = self.build()
        first = self.provider.requests["keywords"][0]
        self.assertFalse(first.schema["additionalProperties"])
        self.assertEqual(first.schema["properties"]["keywords"]["maxItems"], 2)
        self.assertEqual(index.topics[0].sections[0].keywords[0].text, "stress test")
        self.assertEqual(self.provider.events["summary"], 2)
        self.assertEqual(self.provider.events["keywords"], 4)

    def test_too_many_keywords_are_retried(self):
        self.provider.overrides["keywords"] = ['{"keywords": ["one", "two", "three"]}']
        self.build()
        self.assertIn("requested number", self.provider.requests["keywords"][1].prompt)

    def test_exact_quote_and_verifier_rejection_require_regeneration(self):
        self.provider.overrides["summary"] = [json.dumps({
            "title": "Unfounded", "claims": [{"text": "No failures", "evidence": [
                {"chunk_id": "result", "quote": "Fifty cycles"},
            ]}],
        })]
        self.provider.overrides["verification"] = ['{"title_supported": true, "unsupported_claims": [1]}']
        self.build()
        requests = self.provider.requests["summary"]
        self.assertIn("requires a verbatim quote", requests[1].prompt)
        self.assertIn("verification rejected", requests[2].prompt)
        self.assertEqual(self.provider.events["verification"], 3)

    def test_checkpoint_retains_finished_topics_and_verified_stages(self):
        self.provider.overrides["keywords"] = [
            '{"keywords": ["stress test"]}', *(['{"keywords": ["VAT", "vat"]}'] * SETTINGS.max_attempts),
        ]
        with self.assertRaisesRegex(ValueError, "topic 2, section 1"):
            self.build()
        self.assertIn("topic:1", self.rows())
        self.assertTrue(any(key.startswith("topic:2:section:1") and key.endswith(":verified") for key in self.rows()))
        self.assertEqual(self.provider.events["summary"], 2)
        resumed = self.build()
        self.assertEqual(self.provider.events["summary"], 2)
        self.assertEqual(self.provider.events["verification"], 2)
        self.assertEqual(len(resumed.topics), 2)
        with self.assertRaisesRegex(ValueError, "different build"):
            self.build(SETTINGS.model_copy(update={"keyword_limit": 3}))

    def test_long_topics_use_bounded_sections(self):
        passages = tuple(
            Passage(chunk_id=str(i), text="The sample completed the test. " + ("source " * 25) + str(i), embedding=(1, 0, 0))
            for i in range(5)
        )
        settings = SETTINGS.model_copy(update={"context_window": 240, "max_output_tokens": 45})
        index = build_index(
            passages, document=DOCUMENT, settings=settings, runtime=self.provider.runtime(), checkpoint=self.checkpoint,
        )
        self.assertEqual(len(index.topics), 1)
        self.assertGreater(len(index.topics[0].sections), 1)
        self.assertEqual(index.topics[0].chunk_ids, tuple(str(i) for i in range(5)))
        for requests in self.provider.requests.values():
            for request in requests:
                self.assertLessEqual(self.provider.count(request) + request.max_output_tokens, 240)

    def test_an_individually_oversized_source_never_calls_generation(self):
        settings = SETTINGS.model_copy(update={"context_window": 80, "max_output_tokens": 25})
        with self.assertRaisesRegex(ValueError, "split it before indexing"):
            self.build(settings)
        self.assertEqual(self.provider.events, {})
