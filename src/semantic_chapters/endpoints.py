"""Adapt configured vLLM or llama.cpp JSON endpoints to the topic builder."""

import json
import os
import time
from http.client import HTTPException
from typing import Annotated, Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import (
    AnyHttpUrl,
    Field,
    StrictFloat,
    StrictInt,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .generation import VERIFYING, GenerationRequest, ModelOutputError, Runtime
from .index import Record, Text

# busy or unreachable: a later attempt may not get them. Not any 500: a provider such as Regolo answers it to refuse an
# answer that does not fit the schema, and asking again would pay for the same answer. llama.cpp's "Compute error" is
# a failure of the moment, and is tried again
TRANSIENT = frozenset({408, 425, 429, 502, 503, 504})
COMPUTE_ERROR = "compute error"
FIXED = frozenset({  # what each chat request sets itself
    "model", "messages", "response_format", "add_generation_prompt", "chat_template_kwargs", "max_tokens", "stream",
})


class Endpoint(Record):
    model: Text
    url: AnyHttpUrl
    tokenize_url: AnyHttpUrl
    api: Literal["vllm", "llama.cpp"] = "vllm"
    token_env: Text | None = None
    timeout: Annotated[float, Field(gt=0)] = 600.0  # seconds an attempt may wait for the server
    retries: Annotated[int, Field(ge=0, strict=True)] = 3  # further attempts after a network error or a busy server
    sampling: dict[Text, StrictInt | StrictFloat] = Field(default_factory=dict)  # temperature, top_p, seed: as given
    # the provider's own fields, sent with each request to `url`: Regolo's {"disable_fallbacks": true} keeps it from
    # answering with another model
    request_options: dict[Text, Any] = Field(default_factory=dict)
    chat_template_kwargs: dict[Text, Any] = Field(default_factory=dict)  # sent with each chat request and count

    @field_validator("sampling", "request_options")
    @classmethod
    def check_fields(cls, value: dict, info: ValidationInfo) -> dict:
        if FIXED & value.keys():
            raise ValueError(f"{info.field_name} cannot set {', '.join(sorted(FIXED & value.keys()))}")
        return value

    @model_validator(mode="after")
    def check_apart(self) -> "Endpoint":
        if shared := self.sampling.keys() & self.request_options.keys():
            raise ValueError(f"sampling and request_options both set {', '.join(sorted(shared))}")
        return self


Prefix = Annotated[str, StringConstraints(strict=True)]  # kept as written: a prefix often ends with a space


class EmbeddingEndpoint(Endpoint):
    """An embeddings endpoint, with the text its model card asks before each kind of input."""

    query_prefix: Prefix = ""  # before a search query and a keyword
    document_prefix: Prefix = ""  # before a section's text and each claim


class RuntimeSettings(Record):
    generation: Endpoint
    verification: Endpoint
    embeddings: EmbeddingEndpoint


class EndpointError(ValueError):
    """The configured server did not fulfill its API contract."""


class EmbeddingInputTooLong(EndpointError):
    """A text longer than the embedding server reads, refused before it was sent."""

    def __init__(self, message: str, limit: int):
        super().__init__(message)
        self.limit = limit


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _said(error: HTTPError) -> str:
    """The start of what the server said about its error, on one line; nothing when it said nothing."""
    try:
        return " ".join(error.read(600).decode("utf-8", "replace").split())
    except OSError:
        return ""
    finally:
        error.close()


def _call(url: str, payload: dict | None, endpoint: Endpoint) -> dict:
    """The JSON object the server answers to a POST of `payload`, or to a GET when it is None. Each attempt waits at
    most `endpoint.timeout` seconds; a network error or a busy status is tried again after 1, 2, 4 seconds and so on,
    `endpoint.retries` times."""
    headers = {"Content-Type": "application/json"}
    if endpoint.token_env is not None:
        token = os.environ.get(endpoint.token_env)
        if not token:
            raise EndpointError(f"missing endpoint credential in {endpoint.token_env}")
        headers["Authorization"] = f"Bearer {token}"
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    for attempt in range(endpoint.retries + 1):
        request = Request(url, data=body, headers=headers, method="GET" if payload is None else "POST")
        try:
            with build_opener(_NoRedirect()).open(request, timeout=endpoint.timeout) as response:
                data = json.load(response)
            break
        except HTTPError as error:
            said = _said(error)
            transient = error.code in TRANSIENT or (error.code == 500 and COMPUTE_ERROR in said.lower())
            if not transient or attempt == endpoint.retries:
                reason = f": {said[:300]}" if said else ""
                raise EndpointError(f"{endpoint.model}: server returned HTTP {error.code}{reason}") from error
        except (URLError, OSError, HTTPException) as error:  # refused, reset, timed out or cut short
            if attempt == endpoint.retries:
                raise EndpointError(f"{endpoint.model}: no answer from {url} in {attempt + 1} attempts") from error
        except ValueError as error:
            raise EndpointError(f"{endpoint.model}: server response is not JSON") from error
        time.sleep(2.0**attempt)
    if not isinstance(data, dict):
        raise EndpointError(f"{endpoint.model}: server response must be a JSON object")
    return data


def _messages(request: GenerationRequest) -> list[dict]:
    return [{"role": "user", "content": request.prompt}]


def _template(endpoint: Endpoint) -> dict:
    return {"chat_template_kwargs": endpoint.chat_template_kwargs} if endpoint.chat_template_kwargs else {}


def _chat(request: GenerationRequest, endpoint: Endpoint) -> dict:
    return {
        "model": request.model,
        "messages": _messages(request),
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": request.task, "strict": True, "schema": request.schema},
        },
        "add_generation_prompt": True,
        **_template(endpoint),
    }


def http_runtime(
    config: RuntimeSettings, *, context_window: int | None = None, embedding_context_window: int | None = None,
) -> Runtime:
    windows: dict[str, int] = {}  # each server's advertised context, by its tokenize URL

    def chat_endpoint(request: GenerationRequest) -> Endpoint:
        return config.verification if request.task in VERIFYING else config.generation

    def generate(request: GenerationRequest) -> str:
        endpoint = chat_endpoint(request)
        payload = {
            **_chat(request, endpoint), **endpoint.sampling, **endpoint.request_options,
            "max_tokens": request.max_output_tokens,
        }
        reply = _call(str(endpoint.url), payload, endpoint)
        try:
            choice = reply["choices"][0]
            content, finish = choice["message"]["content"], choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise EndpointError(f"{endpoint.model}: invalid chat completion response") from error
        if finish == "length":
            raise ModelOutputError(
                f"the answer reached the limit of {request.max_output_tokens} tokens and was cut off: write fewer and"
                " shorter items"
            )
        return content

    def input_tokens(request: GenerationRequest) -> int:
        endpoint = chat_endpoint(request)
        if endpoint.api == "llama.cpp":
            reply = _call(_beside(endpoint, "/apply-template"), {"messages": _messages(request), **_template(endpoint)},
                          endpoint)
            if not isinstance(reply.get("prompt"), str):
                raise EndpointError(f"{endpoint.model}: apply-template response requires a prompt")
            count = llama_count(endpoint, reply["prompt"], add_special=False)  # the template writes its own BOS
        else:
            count = vllm_count(endpoint, _chat(request, endpoint))
        checked_window(endpoint, context_window)
        return count

    def embed(texts: list[str], prefix: str | None = None) -> list[list[float]]:
        endpoint = config.embeddings
        if embedding_context_window is None:  # nothing compared these texts with a window: the server's limit holds
            for text in texts:
                if embedding_tokens(text) > (limit := checked_window(endpoint, None)):
                    message = f"{endpoint.model}: embedding input exceeds server limit {limit}"
                    raise EmbeddingInputTooLong(message, limit)
        prefix = endpoint.document_prefix if prefix is None else prefix
        payload = {**endpoint.request_options, "model": endpoint.model, "input": [prefix + text for text in texts]}
        reply = _call(str(endpoint.url), payload, endpoint)
        try:
            entries = sorted(reply["data"], key=lambda item: item["index"])
            if [entry["index"] for entry in entries] != list(range(len(texts))):
                raise ValueError("embedding indices do not match request order")
            return [entry["embedding"] for entry in entries]
        except (KeyError, TypeError, ValueError) as error:
            raise EndpointError(f"{endpoint.model}: invalid embedding response") from error

    def embed_queries(texts: list[str]) -> list[list[float]]:
        return embed(texts, config.embeddings.query_prefix)

    def embedding_tokens(text: str) -> int:
        """The tokens of the text with the longer of the two prefixes: what either kind of input would take."""
        endpoint = config.embeddings
        text = max(endpoint.query_prefix, endpoint.document_prefix, key=len) + text
        if endpoint.api == "llama.cpp":
            count = llama_count(endpoint, text, add_special=True)
        else:
            count = vllm_count(endpoint, {"model": endpoint.model, "prompt": text, "add_special_tokens": True})
        checked_window(endpoint, embedding_context_window)
        return count  # even past the server's limit: a build compares it with its window and cuts the text

    def llama_count(endpoint: Endpoint, text: str, *, add_special: bool) -> int:
        reply = _call(str(endpoint.tokenize_url), {"content": text, "add_special": add_special}, endpoint)
        if not isinstance(reply.get("tokens"), list):
            raise EndpointError(f"{endpoint.model}: tokenizer response requires a token list")
        return len(reply["tokens"])

    def vllm_count(endpoint: Endpoint, payload: dict) -> int:
        reply = _call(str(endpoint.tokenize_url), payload, endpoint)
        count = reply.get("count")
        if type(count) is not int or count < 0:
            raise EndpointError(f"{endpoint.model}: tokenizer response requires a nonnegative count")
        windows[str(endpoint.tokenize_url)] = reply.get("max_model_len")  # vLLM states it with every count
        return count

    def checked_window(endpoint: Endpoint, configured: int | None) -> int:
        """The context the server advertises, no smaller than the configured one: llama.cpp's is read once."""
        key = str(endpoint.tokenize_url)
        if endpoint.api == "llama.cpp" and key not in windows:
            settings = _call(_beside(endpoint, "/props"), None, endpoint).get("default_generation_settings")
            windows[key] = settings.get("n_ctx") if isinstance(settings, dict) else None
        limit = windows.get(key)
        if type(limit) is not int or limit < 1:
            raise EndpointError(f"{endpoint.model}: tokenizer response requires the advertised model context")
        if configured is not None and configured > limit:
            raise EndpointError(f"{endpoint.model}: configured context {configured} exceeds server limit {limit}")
        return limit

    prefixes = config.embeddings.document_prefix, config.embeddings.query_prefix
    space = json.dumps({"document": prefixes[0], "query": prefixes[1]}, ensure_ascii=False) if any(prefixes) else ""
    return Runtime(config.generation.model, config.verification.model, config.embeddings.model,
                   generate, lambda texts: embed(texts), input_tokens, embedding_tokens,
                   embed_queries=embed_queries if any(prefixes) else None, embedding_space=space)


def _beside(endpoint: Endpoint, path: str) -> str:
    """A route of the llama.cpp server whose /tokenize the endpoint names."""
    return urljoin(str(endpoint.tokenize_url), path)
