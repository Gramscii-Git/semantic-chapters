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
    shared: tuple[tuple[str, ...], ...]  # for each group, the passages of others that lie at least as close to it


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
        return Grouping((tuple(ids),), 0.0, (), ((),))
    if lower_topics == size:
        return Grouping(tuple((item,) for item in ids), 0.0, (), tuple(() for _ in ids))

    compact = pdist(vectors, metric="cosine")
    distances = squareform(compact)
    candidates = range(lower_topics, upper_topics + 1)
    # Ward joins the two groups whose union stays most compact, so a lone outlier cannot hold a cut while the rest is
    # one group; on unit vectors its Euclidean distance orders pairs as the cosine does. scipy's cut_tree writes the
    # all-singleton cut right only as its first column: ask from the most groups down
    partitions = cut_tree(linkage(vectors, method="ward"), n_clusters=list(reversed(candidates)))[:, ::-1]
    scores, spreads = zip(*(_scores(labels, distances, count) for labels, count in zip(
        partitions.T, candidates, strict=True,
    )), strict=True)
    best = min(range(len(scores)), key=lambda index: (-scores[index], spreads[index]))  # ties: the closer groups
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
    near = _neighbours(labels, distances, len(counts))
    shared = tuple(tuple(ids[index] for index in near[label]) for label in groups)
    return Grouping(tuple(tuple(group) for group in groups.values()), scores[best], moved, shared)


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


def _scores(labels: np.ndarray, distances: np.ndarray, count: int) -> tuple[float, float]:
    """The partition's cosine silhouette, zero for one group or all singletons, and its spread: the mean distance
    from each passage to the other members of its group."""
    counts = np.bincount(labels, minlength=count)
    sizes = counts[labels]
    rows = np.arange(len(labels))
    totals = _distance_sums(labels, distances, count)
    own = totals[rows, labels] / np.maximum(sizes - 1, 1)
    if count == 1 or count == len(labels):
        return 0.0, float(own.mean())
    means = totals / counts
    means[rows, labels] = np.inf
    nearest = means.min(axis=1)
    scale = np.maximum(own, nearest)
    scores = np.divide(nearest - own, scale, out=np.zeros_like(scale), where=(scale > 0) & (sizes > 1))
    return float(scores.mean()), float(own.mean())


def _neighbours(labels: np.ndarray, distances: np.ndarray, count: int) -> list[np.ndarray]:
    """For each group, the passages of other groups whose mean distance to it is no greater than to the other members
    of their own: those the silhouette scores zero or below. A passage alone in its group has none."""
    counts = np.bincount(labels, minlength=count)
    sizes = counts[labels]
    rows = np.arange(len(labels))
    totals = _distance_sums(labels, distances, count)
    own = totals[rows, labels] / np.maximum(sizes - 1, 1)
    near = (totals / counts <= own[:, None]) & (sizes[:, None] > 1)
    near[rows, labels] = False
    return [np.flatnonzero(near[:, group]) for group in range(count)]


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
