"""Cluster passages by cosine distance and enforce explicit size limits."""

from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform


def group_passages(
    passage_ids: Sequence[str],
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    *,
    chapter_count: int,
    min_size: int,
    max_size: int,
) -> list[list[str]]:
    """Return bounded groups of passage IDs in first-passage order."""
    if isinstance(passage_ids, str):
        raise TypeError("passage_ids must be a sequence of IDs")
    ids = list(passage_ids)
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("passage IDs must be nonempty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("passage IDs must be unique")
    if any(type(value) is not int or value < 1 for value in (chapter_count, min_size, max_size)):
        raise ValueError("chapter_count, min_size, and max_size must be positive integers")
    if min_size > max_size or not chapter_count * min_size <= len(ids) <= chapter_count * max_size:
        raise ValueError("chapter count and size limits cannot accommodate the passage count")

    vectors = _unit_vectors(embeddings, len(ids))
    if chapter_count == 1:
        return [ids]
    if chapter_count == len(ids):
        return [[item] for item in ids]

    distances = pdist(vectors, metric="cosine")
    tree = linkage(distances, method="average")
    labels = cut_tree(tree, n_clusters=[chapter_count]).ravel()
    counts = np.bincount(labels, minlength=chapter_count)
    if np.any((counts < min_size) | (counts > max_size)):
        _balance(labels, counts, squareform(distances), min_size, max_size)

    groups: dict[int, list[str]] = {}
    for item, label in zip(ids, labels, strict=True):
        groups.setdefault(int(label), []).append(item)
    return list(groups.values())


def _unit_vectors(embeddings, count: int) -> np.ndarray:
    try:
        vectors = np.asarray(embeddings)
        if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0:
            raise ValueError("provide one embedding per passage, all with the same positive dimension")
        if vectors.dtype.kind not in "iuf":
            raise ValueError("embedding components must be real numbers")
        vectors = vectors.astype(np.float64)
    except TypeError as error:
        raise ValueError("embeddings must be a rectangular numeric matrix") from error
    if not np.all(np.isfinite(vectors)):
        raise ValueError("embedding components must be finite")
    scales = np.max(np.abs(vectors), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("zero embeddings have no cosine distance")
    scaled = vectors / scales
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _balance(
    labels: np.ndarray,
    counts: np.ndarray,
    distances: np.ndarray,
    minimum: int,
    maximum: int,
) -> None:
    """Move the best fitting passage to resolve one size violation at a time."""
    totals = np.column_stack([
        distances[:, labels == group].sum(axis=1) for group in range(len(counts))
    ])
    passages = np.arange(len(labels))
    while np.any((counts < minimum) | (counts > maximum)):
        sizes = counts[labels]
        allowed = (
            (sizes[:, None] > minimum)
            & (counts < maximum)
            & (labels[:, None] != np.arange(len(counts)))
            & ((sizes[:, None] > maximum) | (counts < minimum))
        )
        current = totals[passages, labels] / np.maximum(sizes - 1, 1)
        destination = totals / counts
        gains = np.where(allowed, current[:, None] - destination, -np.inf)
        if not np.any(allowed):
            raise RuntimeError("no admissible move for validated chapter bounds")
        passage, target = np.unravel_index(gains.argmax(), gains.shape)
        source = labels[passage]
        column = distances[:, passage]
        totals[:, source] -= column
        totals[:, target] += column
        counts[source] -= 1
        counts[target] += 1
        labels[passage] = target
