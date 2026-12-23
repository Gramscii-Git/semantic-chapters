import json
import re
import socket
import time
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest import mock

from pydantic import ValidationError

from semantic_chapters.endpoints import EndpointError, RuntimeSettings, http_runtime
from semantic_chapters.generation import GenerationRequest, ModelOutputError

REQUEST = GenerationRequest(
    model="writer", task="summary", prompt="Summarize the passage.", schema={"type": "object"}, max_output_tokens=64,
)


class Server:
    """A model server whose every answer the test writes: `answer(path, body)` gives a status and a JSON body."""

    def __init__(self, answer):
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(None)

            def do_POST(self):
                self.reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

            def reply(self, body):
                calls.append((self.path, body))
                status, payload = answer(self.path, body)
                encoded = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format, *args):
                return

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.http.server_port}"
        self.worker = Thread(target=self.http.serve_forever)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *exception):
        self.http.shutdown()
        self.worker.join()
        self.http.server_close()


def settings(base: str, api: str = "vllm", **fields) -> RuntimeSettings:
    def endpoint(model: str, path: str) -> dict:
        return {"model": model, "url": base + path, "tokenize_url": base + "/tokenize", "api": api, **fields}

    return RuntimeSettings.model_validate({
        "generation": endpoint("writer", "/v1/chat/completions"),
        "verification": endpoint("verifier", "/v1/chat/completions"),
        "embeddings": endpoint("embedder", "/v1/embeddings"),
    })


def llama_cpp(path, body):
    if path == "/apply-template":
        return 200, {"prompt": "<s>user: " + body["messages"][0]["content"]}
    if path == "/tokenize":
        return 200, {"tokens": list(range(len(body["content"].split())))}
    assert path == "/props"
    return 200, {"default_generation_settings": {"n_ctx": 4096}}


class EndpointTest(unittest.TestCase):
    def test_llama_cpp_counts_the_rendered_prompt_and_reads_its_context_once(self):
        with Server(llama_cpp) as server:
            config = settings(server.base, "llama.cpp", chat_template_kwargs={"enable_thinking": False})
            runtime = http_runtime(config, context_window=4096, embedding_context_window=2048)
            self.assertEqual(runtime.count_input_tokens(REQUEST), 4)
            self.assertEqual(runtime.count_input_tokens(REQUEST), 4)
            self.assertEqual(runtime.count_embedding_tokens("two words"), 2)
            with self.assertRaisesRegex(EndpointError, "configured context 8192 exceeds server limit 4096"):
                http_runtime(config, context_window=8192).count_input_tokens(REQUEST)
        paths = [path for path, _ in server.calls]
        self.assertEqual(paths.count("/props"), 2)  # once for each runtime
        template = server.calls[0][1]
        self.assertEqual(template["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(
            [body["add_special"] for path, body in server.calls if path == "/tokenize"], [False, False, True, False],
        )

    def test_the_verifier_answers_both_checks_of_a_claim(self):
        def chat(path, body):
            return 200, {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}

        with Server(chat) as server:
            config = settings(server.base)
            verifier = config.verification.model_copy(update={"url": server.base + "/verifier"})
            runtime = http_runtime(config.model_copy(update={"verification": verifier}))
            for task in ("summary", "verification", "recheck"):
                runtime.generate(replace(REQUEST, task=task))
        self.assertEqual([path for path, _ in server.calls], ["/v1/chat/completions", "/verifier", "/verifier"])

    def test_a_text_longer_than_the_embedder_reads_is_counted_and_refused_only_when_sent(self):
        def short(path, body):
            return (200, {"default_generation_settings": {"n_ctx": 4}}) if path == "/props" else llama_cpp(path, body)

        with Server(short) as server:
            config = settings(server.base, "llama.cpp")
            # the build cuts such a text into pieces, so it needs the count and not a refusal, with or without a window
            self.assertEqual(http_runtime(config, embedding_context_window=4).count_embedding_tokens("a b c d e"), 5)
            self.assertEqual(http_runtime(config).count_embedding_tokens("a b c d e"), 5)
            with self.assertRaisesRegex(EndpointError, "embedding input exceeds server limit 4"):
                http_runtime(config).embed(["a b", "a b c d e"])
        self.assertNotIn("/v1/embeddings", [path for path, body in server.calls])

    def test_prefixes_go_before_documents_and_queries_and_the_longer_one_is_counted(self):
        def vllm(path, body):
            if path == "/tokenize":
                return 200, {"count": len(body["prompt"].split()), "max_model_len": 512}
            return 200, {"data": [{"index": i, "embedding": [1, 0]} for i in range(len(body["input"]))]}

        with Server(vllm) as server:
            chat = {"url": server.base + "/v1/chat/completions", "tokenize_url": server.base + "/tokenize"}
            embeddings = {
                "model": "embedder", "url": server.base + "/v1/embeddings", "tokenize_url": server.base + "/tokenize",
                "document_prefix": "title: none | text: ", "query_prefix": "task: search result | query: ",
            }
            config = RuntimeSettings.model_validate({
                "generation": {"model": "writer", **chat}, "verification": {"model": "verifier", **chat},
                "embeddings": embeddings,
            })
            runtime = http_runtime(config, embedding_context_window=512)
            runtime.embed(["a"])
            runtime.embed_queries(["a"])
            self.assertEqual(runtime.count_embedding_tokens("a"), 6)
        sent = [body for path, body in server.calls]
        self.assertEqual(sent[0]["input"], ["title: none | text: a"])
        self.assertEqual(sent[1]["input"], ["task: search result | query: a"])
        self.assertEqual(sent[2]["prompt"], "task: search result | query: a")
        self.assertEqual(
            json.loads(runtime.embedding_space),
            {"document": "title: none | text: ", "query": "task: search result | query: "},
        )
        self.assertEqual(http_runtime(settings("http://127.0.0.1:9")).embedding_space, "")
        with self.assertRaises(ValidationError):
            RuntimeSettings.model_validate({
                "generation": {"model": "writer", "query_prefix": "query: ", **chat},
                "verification": {"model": "verifier", **chat}, "embeddings": embeddings,
            })

    def test_sampling_request_options_and_template_arguments_reach_the_server_and_a_cut_off_answer_asks_for_less(self):
        def chat(path, body):
            return 200, {"choices": [{"message": {"content": '{"title": "Endur'}, "finish_reason": "length"}]}

        with Server(chat) as server:
            config = settings(
                server.base, sampling={"temperature": 0, "seed": 7}, chat_template_kwargs={"enable_thinking": False},
                request_options={"disable_fallbacks": True},
            )
            with self.assertRaisesRegex(ModelOutputError, "cut off: write fewer and shorter items"):
                http_runtime(config).generate(REQUEST)
        body = server.calls[0][1]
        self.assertEqual(
            (body["temperature"], body["seed"], body["max_tokens"], body["disable_fallbacks"]), (0, 7, 64, True),
        )
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        with self.assertRaisesRegex(ValidationError, "sampling cannot set max_tokens"):
            settings(server.base, sampling={"max_tokens": 4096})
        with self.assertRaisesRegex(ValidationError, "request_options cannot set model"):
            settings(server.base, request_options={"model": "other"})
        with self.assertRaisesRegex(ValidationError, "sampling and request_options both set seed"):
            settings(server.base, sampling={"seed": 7}, request_options={"seed": 8})

    def test_a_silent_server_times_out_and_is_tried_again(self):
        with socket.socket() as silent:
            silent.bind(("127.0.0.1", 0))
            silent.listen(4)  # connections complete in the backlog and are never answered
            runtime = http_runtime(settings(f"http://127.0.0.1:{silent.getsockname()[1]}", timeout=0.2, retries=1))
            started = time.monotonic()
            with (
                mock.patch("semantic_chapters.endpoints.time.sleep") as pause,
                self.assertRaisesRegex(EndpointError, "no answer from .* in 2 attempts"),
            ):
                runtime.generate(REQUEST)
        self.assertLess(time.monotonic() - started, 5)
        pause.assert_called_once_with(1.0)

    def test_busy_answers_are_tried_again_and_refusals_are_not(self):
        compute = (500, {"error": {"code": 500, "message": "Compute error.", "type": "server_error"}})  # llama.cpp
        answers = [(503, {}), (429, {}), compute, (200, {"data": [{"index": 0, "embedding": [1, 0]}]})]
        answers.append((400, {"error": {"message": "the input    is too long"}}))
        answers.append((500, {"error": {"message": "the answer does not fit the schema"}}))  # as Regolo refuses
        with Server(lambda path, body: answers.pop(0)) as server, mock.patch(
            "semantic_chapters.endpoints.time.sleep",
        ) as pause:
            runtime = http_runtime(settings(server.base), embedding_context_window=1024)  # counted by the caller
            self.assertEqual(runtime.embed(["text"]), [[1, 0]])
            refusal = re.escape('HTTP 400: {"error": {"message": "the input is too long"}}')
            with self.assertRaisesRegex(EndpointError, refusal):
                runtime.embed(["text"])
            with self.assertRaisesRegex(EndpointError, "HTTP 500: .*does not fit the schema"):
                runtime.embed(["text"])
        self.assertEqual(len(server.calls), 6)
        self.assertEqual([call.args for call in pause.call_args_list], [(1.0,), (2.0,), (4.0,)])
