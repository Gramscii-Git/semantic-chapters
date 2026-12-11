import json
import subprocess
import sys
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from semantic_chapters import TopicIndex


class ModelServer(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            text = request["messages"][0]["content"] if "messages" in request else request["prompt"]
            response = {"count": len(text.split()), "max_model_len": 1024}
        elif self.path == "/v1/embeddings":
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
        with tempfile.TemporaryDirectory() as temporary, ThreadingHTTPServer(("127.0.0.1", 0), ModelServer) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                self.exercise_cli(Path(temporary), server.server_port)
            finally:
                server.shutdown()
                worker.join()

    def exercise_cli(self, directory: Path, port: int):
        base = f"http://127.0.0.1:{port}"
        chat = {"url": base + "/v1/chat/completions", "tokenize_url": base + "/tokenize"}
        runtime = directory / "runtime.json"
        runtime.write_text(json.dumps({
            "generation": {"model": "writer", **chat},
            "verification": {"model": "verifier", "sampling": {"temperature": 0}, **chat},
            "embeddings": {"model": "embedder", "url": base + "/v1/embeddings", "tokenize_url": base + "/tokenize"},
        }), encoding="utf-8")
        data = directory / "data.json"
        data.write_text(json.dumps({
            "document": {"document_id": "report", "source_language": "English",
                         "output_language": "English", "document_category": "test report"},
            "settings": {"max_topics": 4, "keyword_limit": 3, "chunks_per_keyword": 2,
                         "max_attempts": 2, "context_window": 1024, "max_output_tokens": 128,
                         "embedding_context_window": 1024},
            "passages": [{"chunk_id": " row ", "text": "The sample completed the test.", "embedding": [1, 0]}],
        }), encoding="utf-8")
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
        self.assertEqual(result["topic"]["summary"], "The sample completed the test.")
        self.assertNotIn("embedding", result["topic"]["sections"][0])

    def command(self, *args):
        result = subprocess.run(
            [sys.executable, "-m", "semantic_chapters", *map(str, args)],
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)
