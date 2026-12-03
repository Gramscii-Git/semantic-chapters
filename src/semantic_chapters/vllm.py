"""Adapt configured vLLM JSON endpoints to the topic builder."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import AnyHttpUrl

from .generation import GenerationRequest, Runtime
from .index import Record, Text


class Endpoint(Record):
    model: Text
    url: AnyHttpUrl
    tokenize_url: AnyHttpUrl
    token_env: Text | None = None


class VllmSettings(Record):
    generation: Endpoint
    verification: Endpoint
    embeddings: Endpoint


class VllmError(ValueError):
    """The configured server did not fulfill the vLLM API contract."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(url: AnyHttpUrl, payload: dict, endpoint: Endpoint) -> dict:
    headers = {"Content-Type": "application/json"}
    if endpoint.token_env is not None:
        token = os.environ.get(endpoint.token_env)
        if not token:
            raise VllmError(f"missing endpoint credential in {endpoint.token_env}")
        headers["Authorization"] = f"Bearer {token}"
    request = Request(str(url), data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with build_opener(_NoRedirect()).open(request) as response:
            data = json.load(response)
    except HTTPError as error:
        raise VllmError(f"{endpoint.model}: server returned HTTP {error.code}") from error
    except (URLError, ValueError) as error:
        raise VllmError(f"{endpoint.model}: server request or JSON response failed") from error
    if not isinstance(data, dict):
        raise VllmError(f"{endpoint.model}: server response must be a JSON object")
    return data


def _chat(request: GenerationRequest) -> dict:
    return {
        "model": request.model,
        "messages": [{"role": "user", "content": request.prompt}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": request.task, "strict": True, "schema": request.schema},
        },
        "add_generation_prompt": True,
    }


def vllm_runtime(
    config: VllmSettings, *, context_window: int | None = None, embedding_context_window: int | None = None,
) -> Runtime:
    def chat_endpoint(request: GenerationRequest) -> Endpoint:
        return config.verification if request.task == "verification" else config.generation

    def generate(request: GenerationRequest) -> str:
        endpoint = chat_endpoint(request)
        reply = _post(endpoint.url, {**_chat(request), "max_tokens": request.max_output_tokens}, endpoint)
        try:
            content = reply["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise VllmError(f"{endpoint.model}: invalid chat completion response") from error
        return content

    def input_tokens(request: GenerationRequest) -> int:
        endpoint = chat_endpoint(request)
        return _token_count(endpoint, _chat(request), configured_window=context_window)

    def embed(texts: list[str]) -> list[list[float]]:
        endpoint = config.embeddings
        reply = _post(endpoint.url, {"model": endpoint.model, "input": texts}, endpoint)
        try:
            entries = sorted(reply["data"], key=lambda item: item["index"])
            if [entry["index"] for entry in entries] != list(range(len(texts))):
                raise ValueError("embedding indices do not match request order")
            return [entry["embedding"] for entry in entries]
        except (KeyError, TypeError, ValueError) as error:
            raise VllmError(f"{endpoint.model}: invalid embedding response") from error

    def embedding_tokens(text: str) -> int:
        endpoint = config.embeddings
        return _token_count(
            endpoint, {"model": endpoint.model, "prompt": text, "add_special_tokens": True},
            configured_window=embedding_context_window, check_input_size=True,
        )

    return Runtime(config.generation.model, config.verification.model, config.embeddings.model,
                   generate, embed, input_tokens, embedding_tokens)


def _token_count(
    endpoint: Endpoint, payload: dict, *, configured_window: int | None, check_input_size: bool = False,
) -> int:
    result = _post(endpoint.tokenize_url, payload, endpoint)
    count = result.get("count")
    if type(count) is not int or count < 0:
        raise VllmError(f"{endpoint.model}: tokenizer response requires a nonnegative count")
    window = result.get("max_model_len")
    if type(window) is not int or window < 1:
        raise VllmError(f"{endpoint.model}: tokenizer response requires the advertised model context")
    if configured_window is not None and configured_window > window:
        raise VllmError(f"{endpoint.model}: configured context {configured_window} exceeds server limit {window}")
    if check_input_size and count > window:
        raise VllmError(f"{endpoint.model}: embedding input exceeds server limit {window}")
    return count
