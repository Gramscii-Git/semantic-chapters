"""Checks against real servers, skipped unless SEMANTIC_CHAPTERS_LIVE_RUNTIME names a runtime file as the CLI reads."""

import json
import os
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from semantic_chapters.endpoints import Endpoint, RuntimeSettings, _chat, http_runtime
from semantic_chapters.generation import GenerationRequest

RUNTIME = os.environ.get("SEMANTIC_CHAPTERS_LIVE_RUNTIME")
ROOM = 64  # tokens for the whole small answer: a provider may refuse an answer cut off before its JSON ends
SCHEMA = {
    "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False,
}


def _read(endpoint: Endpoint, payload: dict) -> int:
    """The prompt tokens the server says it read to answer `payload`."""
    headers = {"Content-Type": "application/json"}
    if endpoint.token_env is not None:
        headers["Authorization"] = f"Bearer {os.environ[endpoint.token_env]}"
    request = Request(str(endpoint.url), json.dumps(payload).encode("utf-8"), headers)
    with urlopen(request, timeout=endpoint.timeout) as response:
        return json.load(response)["usage"]["prompt_tokens"]


@unittest.skipUnless(RUNTIME, "set SEMANTIC_CHAPTERS_LIVE_RUNTIME to a runtime file to check real servers")
class LiveServerTest(unittest.TestCase):
    def test_token_counts_equal_the_tokens_the_servers_read(self):
        config = RuntimeSettings.model_validate_json(Path(RUNTIME).read_bytes())
        runtime = http_runtime(config)
        for endpoint, task in ((config.generation, "summary"), (config.verification, "verification")):
            for prompt in ("Say ok.", "Summarize: " + "The sample withstood forty cycles.\n" * 200):
                with self.subTest(task=task, length=len(prompt)):
                    request = GenerationRequest(
                        model=endpoint.model, task=task, prompt=prompt, schema=SCHEMA, max_output_tokens=ROOM,
                    )
                    payload = {
                        **_chat(request, endpoint), **endpoint.sampling, **endpoint.request_options,
                        "max_tokens": ROOM,
                    }
                    self.assertEqual(runtime.count_input_tokens(request), _read(endpoint, payload))
        for text in ("Fatigue", "The sample withstood forty cycles.\n" * 20):
            with self.subTest(embedding=len(text)):
                # counted with the longer prefix, so the text the server reads carries it
                prefix = max(config.embeddings.query_prefix, config.embeddings.document_prefix, key=len)
                payload = {
                    **config.embeddings.request_options, "model": config.embeddings.model, "input": [prefix + text],
                }
                self.assertEqual(runtime.count_embedding_tokens(text), _read(config.embeddings, payload))
