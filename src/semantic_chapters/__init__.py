"""Group, summarize, verify, and search document topics."""

from .build import build_index, claim_vectors, embed_claims
from .clustering import group_passages
from .evaluation import Question, Questions, evaluate
from .generation import GenerationRequest, Runtime
from .index import ClaimMatch, Document, IndexSettings, Passage, TopicIndex, decode_vectors, encode_vector

__all__ = [
    "ClaimMatch", "Document", "GenerationRequest", "IndexSettings", "Passage", "Question", "Questions", "Runtime",
    "TopicIndex", "build_index", "claim_vectors", "decode_vectors", "embed_claims", "encode_vector", "evaluate",
    "group_passages",
]
