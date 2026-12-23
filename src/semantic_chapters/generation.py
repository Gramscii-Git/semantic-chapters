"""Validate prompt contracts and make budgeted structured generation requests."""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.resources import files
from string import Formatter
from typing import TypeVar

import numpy as np
from pydantic import ValidationError

from .index import IndexSettings, Record

T = TypeVar("T", bound=Record)
VERIFYING = frozenset({"verification", "recheck"})  # the tasks of the verification model
_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\Z", re.IGNORECASE | re.DOTALL)


class ModelOutputError(ValueError):
    """The model output fails its format or grounding contract."""


class InputBudgetError(ValueError):
    """The request cannot fit within the configured model context."""


@dataclass(frozen=True)
class GenerationRequest:
    model: str
    task: str
    prompt: str
    schema: dict
    max_output_tokens: int


@dataclass(frozen=True)
class Runtime:
    generation_model: str
    verification_model: str
    embedding_model: str
    generate: Callable[[GenerationRequest], str]
    embed: Callable[[list[str]], Sequence[Sequence[float]] | np.ndarray]
    count_input_tokens: Callable[[GenerationRequest], int]
    count_embedding_tokens: Callable[[str], int]
    embed_queries: Callable[[list[str]], Sequence[Sequence[float]] | np.ndarray] | None = None  # None: as documents
    embedding_space: str = ""  # how texts are written for the embedder: an index is searched by a runtime of its space


def load_prompt(name: str, values: set[str]) -> str:
    prompt = files("semantic_chapters").joinpath("prompts", name).read_text(encoding="utf-8")
    fields = [
        (field, spec, conversion) for _, field, spec, conversion in Formatter().parse(prompt)
        if field is not None
    ]
    if {field for field, _, _ in fields} != values or any(
        spec or conversion is not None for _, spec, conversion in fields
    ):
        raise ValueError(f"{name} must declare exactly these placeholders: {', '.join(sorted(values))}")
    return prompt


def fits(runtime: Runtime, request: GenerationRequest, window: int, *, reserve: int = 0) -> bool:
    count = runtime.count_input_tokens(request)
    if type(count) is not int or count < 0:
        raise ValueError("the tokenizer must return a nonnegative integer")
    return count + request.max_output_tokens + reserve <= window


def checked_output(
    runtime: Runtime,
    settings: IndexSettings,
    request_for: Callable[[str], GenerationRequest],
    output: type[T],
    check: Callable[[T], None] | None = None,
    *,
    feedback: str = "",
) -> T:
    """A valid answer to the request, asked again with what was wrong until one passes `check`; `feedback` is what the
    first request is told."""
    for attempt in range(1, settings.max_attempts + 1):
        request, shown = request_for(feedback), feedback
        # sections are packed for a request without feedback: a feedback the context cannot hold is shortened, and
        # dropped at last, rather than stopping the build
        while shown and not fits(runtime, request, settings.context_window):
            shown = _shorter(shown)
            request = request_for(shown)
        if not fits(runtime, request, settings.context_window):
            raise InputBudgetError(f"{request.task} exceeds the configured model context")
        try:
            raw = runtime.generate(request)  # which raises ModelOutputError for an answer cut off at the limit
            if not isinstance(raw, str):
                raise ModelOutputError("return a JSON string")
            cleaned = raw.strip()
            fenced = _FENCE.fullmatch(cleaned)
            result = output.model_validate_json(fenced[1] if fenced else cleaned)
            if check is not None:
                check(result)
        except (ValidationError, ModelOutputError) as error:
            feedback = _validation_feedback(error)
            if attempt == settings.max_attempts:
                raise ModelOutputError(f"{request.task} failed after {attempt} attempts: {feedback}") from error
        else:
            return result
    raise RuntimeError("max_attempts must be positive")


def _shorter(feedback: str) -> str:
    """The first half of a feedback, marked as cut, or nothing once too little would be left to name a problem."""
    kept = feedback.removesuffix("...")[:len(feedback) // 2].rstrip()
    return f"{kept}..." if len(kept) >= 20 else ""


def _validation_feedback(error: ValidationError | ModelOutputError) -> str:
    if isinstance(error, ModelOutputError):
        return str(error)
    violations = sorted({item["type"] for item in error.errors(include_input=False)})
    if "json_invalid" in violations:  # under a JSON schema, almost always an answer cut off at the output limit
        return "Return one complete JSON object: if the answer was cut off, write fewer and shorter items"
    return f"Fix the JSON schema violations: {', '.join(violations)}"
