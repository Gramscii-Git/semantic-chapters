import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import ClassVar

from test_index import DOCUMENT, PASSAGES, SETTINGS, Provider

from semantic_chapters import TopicIndex, build_index
from semantic_chapters.__main__ import BuildInput, _write
from semantic_chapters.build import EMBED_BATCH
from semantic_chapters.endpoints import RuntimeSettings, http_runtime

PROJECT = Path(__file__).resolve().parents[1]


class ModelServer(BaseHTTPRequestHandler):
    embedded: ClassVar[list[str]] = []  # every text sent for a vector

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/tokenize", "/tokenize/short"):  # the second is of a model that reads six tokens
            text = request["messages"][0]["content"] if "messages" in request else request["prompt"]
            response = {"count": len(text.split()), "max_model_len": 1024 if self.path == "/tokenize" else 6}
        elif self.path == "/v1/embeddings":
            assert request["input"]  # as llama.cpp, which refuses an empty request
            self.embedded.extend(request["input"])
            response = {"data": [
                {"index": i, "embedding": [1, 0]} for i in reversed(range(len(request["input"])))
            ]}
        else:
            assert self.path == "/v1/chat/completions"
            assert request["response_format"]["type"] == "json_schema"
            contract = request["response_format"]["json_schema"]
            assert contract["strict"] is True
            assert contract["schema"]["additionalProperties"] is False
            if contract["name"] == "summary":
                content = {"title": "Fatigue testing", "claims": [{
                    "text": "The sample completed the test.",
                    "evidence": [{"chunk_id": " row ", "quote": "The sample completed the test."}],
                }]}
            elif contract["name"] == "verification":
                assert request["temperature"] == 0
                content = {"title_supported": True, "unsupported_claims": []}
            else:
                content = {"keywords": ["fatigue"]}
            response = {"choices": [{"message": {"content": json.dumps(content)}}]}
        encoded = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format, *args):
        return


class CommandTest(unittest.TestCase):
    def test_build_and_search_installed_cli_against_http_contract(self):
        self.served(self.exercise_cli)

    def test_a_summary_longer_than_the_embedding_server_reads_is_embedded_in_pieces(self):
        self.served(self.exercise_pieces)

    def test_a_build_from_python_without_an_embedding_window_embeds_a_long_summary_in_pieces(self):
        self.served(self.exercise_pieces_from_python)

    def test_embed_claims_adds_vectors_to_an_index_built_without_them(self):
        self.served(self.exercise_embed_claims)

    def test_embed_adds_a_vector_to_each_passage_and_names_one_too_long(self):
        self.served(self.exercise_embed)

    def test_embed_sends_no_empty_request_when_the_longest_passage_is_alone_in_its_batch(self):
        self.served(self.exercise_embed_alone)

    @unittest.skipUnless(os.name == "posix", "permissions are POSIX modes")
    def test_an_output_is_readable_as_any_new_file_and_keeps_its_permissions_when_written_again(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "topics.json"
            for umask, mode in ((0o022, 0o644), (0o077, 0o600)):
                before = os.umask(umask)
                try:
                    _write(output, "{}")
                finally:
                    os.umask(before)
                self.assertEqual(stat.S_IMODE(output.stat().st_mode), mode)
                output.unlink()
            _write(output, "{}")
            output.chmod(0o640)
            _write(output, '{"again": true}')
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o640)
            self.assertEqual(output.read_text(encoding="utf-8"), '{"again": true}')
            self.assertEqual(list(Path(temporary).iterdir()), [output])  # no temporary file stays

    def served(self, exercise):
        with tempfile.TemporaryDirectory() as temporary, ThreadingHTTPServer(("127.0.0.1", 0), ModelServer) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                exercise(Path(temporary), server.server_port)
            finally:
                server.shutdown()
                worker.join()

    def inputs(
        self, directory: Path, port: int, *, tokenize="/tokenize", embedding_context_window=1024, claim_embeddings=True,
    ):
        base = f"http://127.0.0.1:{port}"
        chat = {"url": base + "/v1/chat/completions", "tokenize_url": base + "/tokenize"}
        runtime = directory / "runtime.json"
        runtime.write_text(json.dumps({
            "generation": {"model": "writer", **chat},
            "verification": {"model": "verifier", "sampling": {"temperature": 0}, **chat},
            "embeddings": {"model": "embedder", "url": base + "/v1/embeddings", "tokenize_url": base + tokenize},
        }), encoding="utf-8")
        data = directory / "data.json"
        data.write_text(json.dumps({
            "document": {"document_id": "report", "source_language": "English",
                         "output_language": "English", "document_category": "test report"},
            "settings": {"max_topics": 4, "keyword_limit": 3, "chunks_per_keyword": 2,
                         "max_attempts": 2, "context_window": 1024, "max_output_tokens": 128,
                         "embedding_context_window": embedding_context_window, "claim_embeddings": claim_embeddings},
            "passages": [{"chunk_id": " row ", "text": "The sample completed the test.", "embedding": [1, 0]}],
        }), encoding="utf-8")
        return runtime, data

    def exercise_pieces(self, directory: Path, port: int):
        runtime, data = self.inputs(
            directory, port, tokenize="/tokenize/short", embedding_context_window=6, claim_embeddings=False,
        )
        ModelServer.embedded.clear()
        result = self.command(
            "build", data, "--runtime", runtime, "--checkpoint", directory / "build.sqlite",
            "--output", directory / "topics.json",
        )
        self.assertEqual(result["unverified_sections"], 0)
        # title, claim and keyword hold eight words: two pieces of whole lines, then the keyword on its own
        self.assertEqual(
            ModelServer.embedded, ["Fatigue testing", "The sample completed the test.\nfatigue", "fatigue"],
        )

    def exercise_pieces_from_python(self, directory: Path, port: int):
        runtime, data = self.inputs(
            directory, port, tokenize="/tokenize/short", embedding_context_window=6, claim_embeddings=False,
        )
        request = BuildInput.model_validate_json(data.read_bytes())
        ModelServer.embedded.clear()
        index = build_index(
            request.passages, document=request.document, settings=request.settings,
            runtime=http_runtime(RuntimeSettings.model_validate_json(runtime.read_bytes())),
            checkpoint=directory / "build.sqlite",
        )
        self.assertIsNotNone(index.topics[0].sections[0].summary)
        self.assertEqual(
            ModelServer.embedded, ["Fatigue testing", "The sample completed the test.\nfatigue", "fatigue"],
        )

    def exercise_embed_claims(self, directory: Path, port: int):
        runtime, data = self.inputs(directory, port, claim_embeddings=False)
        self.command("build", data, "--runtime", runtime, "--checkpoint", directory / "build.sqlite",
                     "--output", directory / "topics.json")
        before = TopicIndex.model_validate_json((directory / "topics.json").read_bytes())
        self.assertIsNone(before.topics[0].sections[0].claim_embeddings)
        found = self.command("search", directory / "topics.json", "fatigue", "--runtime", runtime, "--limit", 1,
                             "--min-score", 0)
        self.assertNotIn("claims", found)
        ModelServer.embedded.clear()
        for refused in (
            self.failure("claims", directory / "topics.json", "fatigue", "--runtime", runtime, "--limit", 1,
                         "--min-score", 0),
            self.failure("search", directory / "topics.json", "fatigue", "--runtime", runtime, "--limit", 1,
                         "--min-score", 0, "--rank", "claims"),
        ):
            self.assertIn("this index holds no claim embeddings", refused)
        self.assertEqual(ModelServer.embedded, [])  # refused before the question is paid for
        result = self.command("embed-claims", directory / "topics.json", "--runtime", runtime,
                              "--embedding-context-window", 1024, "--output", directory / "claims.json")
        self.assertEqual(result, {"output": str(directory / "claims.json"), "sections": 1, "claims": 1, "dimension": 2})
        after = TopicIndex.model_validate_json((directory / "claims.json").read_bytes())
        self.assertEqual(len(after.topics[0].sections[0].claim_embeddings), 1)
        same = self.failure("embed-claims", directory / "claims.json", "--runtime", runtime,
                            "--embedding-context-window", 1024, "--output", directory / "claims.json")
        self.assertIn("distinct", same)
        if (directory / "CLAIMS.JSON").exists():  # a file system that ignores case: one file, two spellings
            same = self.failure("embed-claims", directory / "claims.json", "--runtime", runtime,
                                "--embedding-context-window", 1024, "--output", directory / "CLAIMS.JSON")
            self.assertIn("distinct", same)

    def exercise_embed(self, directory: Path, port: int):
        runtime, _ = self.inputs(directory, port)
        text = directory / "text.json"
        text.write_text(json.dumps({"max_topics": 2, "passages": [
            {"chunk_id": "a", "text": "The sample completed the whole fatigue test.", "embedding": [9, 9]},
            {"chunk_id": "b", "text": "The invoice covers April."},
        ]}), encoding="utf-8")
        output = directory / "passages.json"
        result = self.command("embed", text, "--runtime", runtime, "--output", output)
        self.assertEqual(result, {"output": str(output), "passages": 2, "dimension": 2})
        written = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(written["max_topics"], 2)
        self.assertEqual([item["embedding"] for item in written["passages"]], [[1, 0], [1, 0]])
        self.assertEqual(written["passages"][1]["text"], "The invoice covers April.")
        self.command("group", output)
        short, _ = self.inputs(directory, port, tokenize="/tokenize/short")
        refused = self.failure("embed", text, "--runtime", short, "--output", output)
        self.assertIn("passage 'a': embedder: embedding input exceeds server limit 6", refused)
        payload = json.loads(text.read_text(encoding="utf-8"))
        payload["passages"].append({"chunk_id": "c", "text": "The invoice also covers May and the whole of June."})
        text.write_text(json.dumps(payload), encoding="utf-8")
        ModelServer.embedded.clear()
        refused = self.failure("embed", text, "--runtime", short, "--output", output)
        self.assertIn("passages 'a', 'c': embedder: embedding input exceeds server limit 6", refused)
        self.assertEqual(ModelServer.embedded, [])  # every passage is checked before any is paid for
        for wrong, cause in (
            ({"chunk_id": "a", "text": "Text.", "page": 3}, "page"),
            ({"chunk_id": "a", "text": "   "}, "text"),
            ({"chunk_id": "b", "text": "Text."}, "unique"),
        ):
            payload["passages"] = [{"chunk_id": "b", "text": "Other."}, wrong]
            text.write_text(json.dumps(payload), encoding="utf-8")
            self.assertIn(cause, self.failure("embed", text, "--runtime", runtime, "--output", output))
        closed = json.loads(runtime.read_text(encoding="utf-8"))
        closed["embeddings"].update(url="http://127.0.0.1:9/v1/embeddings", tokenize_url="http://127.0.0.1:9/tokenize",
                                    retries=0)
        (directory / "closed.json").write_text(json.dumps(closed), encoding="utf-8")
        payload["passages"] = [{"chunk_id": "b", "text": "Other."}]
        text.write_text(json.dumps(payload), encoding="utf-8")
        self.assertNotIn("passage", self.failure("embed", text, "--runtime", directory / "closed.json",
                                                 "--output", output))

    def exercise_embed_alone(self, directory: Path, port: int):
        runtime, _ = self.inputs(directory, port)
        text, output = directory / "text.json", directory / "passages.json"
        for count in (1, EMBED_BATCH + 1):
            with self.subTest(passages=count):
                texts = [f"Passage {number}." for number in range(count - 1)] + ["The longest passage of them all."]
                text.write_text(json.dumps({"passages": [
                    {"chunk_id": str(number), "text": item} for number, item in enumerate(texts)
                ]}), encoding="utf-8")
                ModelServer.embedded.clear()
                result = self.command("embed", text, "--runtime", runtime, "--output", output)
                self.assertEqual(result, {"output": str(output), "passages": count, "dimension": 2})
                self.assertEqual(sorted(ModelServer.embedded), sorted(texts))  # each passage is paid for once

    def exercise_cli(self, directory: Path, port: int):
        runtime, data = self.inputs(directory, port)
        output = directory / "topics.json"
        checkpoint = directory / "build.sqlite"
        result = self.command(
            "build", data, "--runtime", runtime, "--checkpoint", checkpoint, "--output", output,
        )
        self.assertEqual((result["topics"], result["unverified_sections"]), (1, 0))
        self.assertEqual((result["silhouette"], result["topics_at_limit"]), (0, False))
        self.assertTrue(checkpoint.is_file())
        index = TopicIndex.model_validate_json(output.read_bytes())
        self.assertEqual(index.verification_model, "verifier")
        self.assertEqual(index.topics[0].sections[0].keywords[0].chunk_ids, (" row ",))
        result = self.command(
            "search", output, "fatigue", "--runtime", runtime, "--limit", 1, "--min-score", .5,
        )
        self.assertEqual(result["topic"]["chunk_ids"], [" row "])
        self.assertNotIn("sections", result["topic"])
        self.assertNotIn("summary", result["topic"])
        self.assertEqual(result["claims"][0]["text"], "The sample completed the test.")
        self.assertEqual(result["claims"][0]["section"], 1)
        result = self.command(
            "search", output, "fatigue", "--runtime", runtime, "--limit", 1, "--min-score", .5, "--full",
        )
        self.assertEqual(result["topic"]["summary"], "The sample completed the test.")
        self.assertNotIn("embedding", result["topic"]["sections"][0])
        self.assertNotIn("claim_embeddings", result["topic"]["sections"][0])
        result = self.command("claims", output, "fatigue", "--runtime", runtime, "--limit", 1, "--min-score", .5)
        self.assertEqual((result["topic"], result["section"], result["section_title"]), (1, 1, "Fatigue testing"))
        questions = directory / "questions.json"
        questions.write_text(json.dumps({"questions": [{"question": "fatigue", "chunk_ids": [" row "]}]}),
                             encoding="utf-8")
        measured = self.command("evaluate", output, questions, "--runtime", runtime)
        self.assertEqual(measured["methods"]["claims"]["hit@1"], 1.0)
        self.assertEqual(result["evidence"][0]["chunk_id"], " row ")
        prefixed = json.loads(runtime.read_text(encoding="utf-8"))
        prefixed["embeddings"]["query_prefix"] = "query: "
        (directory / "prefixed.json").write_text(json.dumps(prefixed), encoding="utf-8")
        for refused in (
            self.failure("search", output, "fatigue", "--runtime", directory / "prefixed.json", "--limit", 1,
                         "--min-score", .5),
            self.failure("claims", output, "fatigue", "--runtime", directory / "prefixed.json", "--limit", 1,
                         "--min-score", .5),
            self.failure("evaluate", output, questions, "--runtime", directory / "prefixed.json"),
            self.failure("embed-claims", output, "--runtime", directory / "prefixed.json",
                         "--embedding-context-window", 1024, "--output", directory / "again.json"),
        ):
            self.assertIn("runtime and index must write texts for the embedder the same way", refused)

    def test_errors_name_their_cause_before_any_model_is_called(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            closed = {"url": "http://127.0.0.1:9/v1", "tokenize_url": "http://127.0.0.1:9/tokenize", "retries": 0}
            runtime = directory / "runtime.json"
            runtime.write_text(json.dumps({
                name: {"model": name, **closed} for name in ("generation", "verification", "embeddings")
            }), encoding="utf-8")
            build = PROJECT / "examples" / "build.json"
            lone = directory / "lone.json"
            lone.write_text('{"passages": [{"chunk_id": "a", "embedding": [1, 0]}]}', encoding="utf-8")
            self.assertIn("max_topics", self.failure("group", lone))
            self.assertIn("semantic-chapters: ", self.failure("group", lone))
            lone.write_text('{"max_topics": 2, "passages": [{"chunk_id": "a"}]}', encoding="utf-8")
            self.assertIn("passages.0.embedding", self.failure("group", lone))
            passage = '"passages": [{"chunk_id": "a", "embedding": [1, 0]}]'
            lone.write_text('{"settings": {}, "max_topics": 2, ' + passage + "}", encoding="utf-8")
            self.assertIn("settings.max_topics", self.failure("group", lone))  # a build input keeps them in settings
            lone.write_text('{"settings": null, ' + passage + "}", encoding="utf-8")
            self.assertRegex(self.failure("group", lone), r"settings\n.*valid dictionary")
            lone.write_text('{"max_topics": 2}', encoding="utf-8")
            self.assertRegex(self.failure("group", lone), r"passages\n.*Field required")
            taken = self.failure("build", build, "--runtime", runtime, "--checkpoint", directory / "c.sqlite",
                                 "--output", directory)
            self.assertIn("is a directory", taken)
            locked = directory / "locked"
            locked.mkdir(mode=0o500)
            try:
                shut = self.failure("build", build, "--runtime", runtime, "--checkpoint", directory / "c.sqlite",
                                    "--output", locked / "topics.json")
            finally:
                locked.chmod(0o700)
            self.assertIn("is not writable", shut)
            self.assertFalse((directory / "c.sqlite").exists())
            missing = self.failure("build", build, "--runtime", runtime, "--checkpoint", directory / "a.sqlite",
                                   "--output", directory / "absent" / "topics.json")
            self.assertIn("directory", missing)
            self.assertFalse((directory / "a.sqlite").exists())
            (directory / "b.sqlite").write_text("not a database", encoding="utf-8")
            broken = self.failure("build", build, "--runtime", runtime, "--checkpoint", directory / "b.sqlite",
                                  "--output", directory / "topics.json")
            self.assertIn("checkpoint", broken)
            self.assertIn("not a database", broken)

    def test_evaluate_reads_query_embeddings_and_calls_no_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            index = build_index(
                PASSAGES, document=DOCUMENT, settings=SETTINGS, runtime=Provider().runtime(),
                checkpoint=directory / "build.sqlite",
            )
            (directory / "topics.json").write_text(index.model_dump_json(), encoding="utf-8")
            (directory / "questions.json").write_text(json.dumps({"questions": [
                {"question": "How many cycles?", "chunk_ids": ["result"]},
                {"question": "Is VAT included?", "chunk_ids": ["vat"]},
                {"question": "Which month?", "chunk_ids": ["invoice"]},
            ]}), encoding="utf-8")
            (directory / "queries.json").write_text("[[1, 0, 0.3], [0, 1, 0.3], [1, 0, 0.3]]", encoding="utf-8")
            (directory / "passages.json").write_text(json.dumps({"passages": [
                item.model_dump(mode="json") for item in PASSAGES
            ]}), encoding="utf-8")
            result = self.command(
                "evaluate", directory / "topics.json", directory / "questions.json",
                "--query-embeddings", directory / "queries.json", "--passages", directory / "passages.json",
            )
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["methods"]["topics_by_section"]["mrr"], .8333)
        self.assertEqual(result["methods"]["passages"]["mrr"], .75)

    def test_group_reads_a_build_input(self):
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", "group", str(PROJECT / "examples" / "build.json")],
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(result.stdout)["topics"], [
            ["test-method", "test-results"], ["billing-period", "billing-total"],
        ])

    def failure(self, *args) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", *map(str, args)], check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        return result.stderr

    def command(self, *args):
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", *map(str, args)],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)
