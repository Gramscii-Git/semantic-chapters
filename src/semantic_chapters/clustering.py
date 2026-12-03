"""Choose and optionally balance topic groups by cosine distance."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform


@dataclass(frozen=True)
class Grouping:
    groups: tuple[tuple[str, ...], ...]
    silhouette: float
    reassignments: tuple[tuple[str, int, int], ...]


def group_passages(
    passage_ids: Sequence[str],
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    *,
    max_topics: int,
    min_size: int | None = None,
    max_size: int | None = None,
) -> Grouping:
    """Select a partition and report membership changes caused by size bounds."""
    if isinstance(passage_ids, str):
        raise TypeError("passage_ids must be a sequence of IDs")
    ids = list(passage_ids)
    if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("provide at least one nonblank passage ID")
    if len(set(ids)) != len(ids):
        raise ValueError("passage IDs must be unique")
    numbers = [max_topics, *(value for value in (min_size, max_size) if value is not None)]
    if any(type(value) is not int or value < 1 for value in numbers):
        raise ValueError("topic and size limits must be positive integers")

    size = len(ids)
    lower_size = 1 if min_size is None else min_size
    upper_size = size if max_size is None else max_size
    lower_topics = (size + upper_size - 1) // upper_size
    upper_topics = min(max_topics, size // lower_size)
    if lower_size > upper_size or lower_topics > upper_topics:
        raise ValueError("topic and size limits cannot accommodate the passage count")

    vectors = unit_vectors(embeddings, size)
    if upper_topics == 1:
        return Grouping((tuple(ids),), 0.0, ())
    if lower_topics == size:
        return Grouping(tuple((item,) for item in ids), 0.0, ())

    compact = pdist(vectors, metric="cosine")
    distances = squareform(compact)
    candidates = range(lower_topics, upper_topics + 1)
    partitions = cut_tree(linkage(compact, method="average"), n_clusters=list(candidates))
    scores = [_silhouette(labels, distances, count) for labels, count in zip(
        partitions.T, candidates, strict=True,
    )]
    best = int(np.argmax(scores))
    initial = partitions[:, best]
    labels = initial.copy()
    counts = np.bincount(labels, minlength=candidates[best])
    if np.any((counts < lower_size) | (counts > upper_size)):
        _balance(labels, counts, distances, lower_size, upper_size)

    groups: dict[int, list[str]] = {}
    for item, label in zip(ids, labels, strict=True):
        groups.setdefault(int(label), []).append(item)
    numbers_by_label = {label: number for number, label in enumerate(groups, start=1)}
    moved = tuple(
        (item, numbers_by_label[before], numbers_by_label[after])
        for item, before, after in zip(ids, initial, labels, strict=True) if before != after
    )
    return Grouping(tuple(tuple(group) for group in groups.values()), scores[best], moved)


def unit_vectors(embeddings, count: int) -> np.ndarray:
    vectors = np.asarray(embeddings)
    if vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0:
        raise ValueError("provide one embedding per item, all with the same positive dimension")
    if vectors.dtype.kind not in "iuf":
        raise ValueError("embedding components must be real numbers")
    vectors = vectors.astype(np.float64)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("embedding components must be finite")
    scales = np.max(np.abs(vectors), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("zero embeddings have no cosine distance")
    scaled = vectors / scales
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _distance_sums(labels: np.ndarray, distances: np.ndarray, count: int) -> np.ndarray:
    return np.column_stack([distances[:, labels == group].sum(axis=1) for group in range(count)])


def _silhouette(labels: np.ndarray, distances: np.ndarray, count: int) -> float:
    if count == 1 or count == len(labels):
        return 0.0
    counts = np.bincount(labels, minlength=count)
    sizes = counts[labels]
    rows = np.arange(len(labels))
    totals = _distance_sums(labels, distances, count)
    own = totals[rows, labels] / np.maximum(sizes - 1, 1)
    means = totals / counts
    means[rows, labels] = np.inf
    nearest = means.min(axis=1)
    scale = np.maximum(own, nearest)
    scores = np.divide(nearest - own, scale, out=np.zeros_like(scale), where=(scale > 0) & (sizes > 1))
    return float(scores.mean())


def _balance(labels, counts, distances, minimum: int, maximum: int) -> None:
    totals = _distance_sums(labels, distances, len(counts))
    positions = np.arange(len(labels))
    while np.any((counts < minimum) | (counts > maximum)):
        sizes = counts[labels]
        allowed = (
            (sizes[:, None] > minimum)
            & (counts < maximum)
            & (labels[:, None] != np.arange(len(counts)))
            & ((sizes[:, None] > maximum) | (counts < minimum))
        )
        if not np.any(allowed):
            raise RuntimeError("no admissible move for validated topic bounds")
        current = totals[positions, labels] / np.maximum(sizes - 1, 1)
        gains = np.where(allowed, current[:, None] - totals / counts, -np.inf)
        passage, target = np.unravel_index(gains.argmax(), gains.shape)
        source = labels[passage]
        column = distances[:, passage]
        totals[:, source] -= column
        totals[:, target] += column
        counts[source] -= 1
        counts[target] += 1
        labels[passage] = target
