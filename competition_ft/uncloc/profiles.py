"""The question files of step 2, the per-question uncertainty profile and the rank correlation that reads it.
numpy only."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

MEASURES = ("entropy", "uc", "cheap")
SEGMENTS = ("early", "middle", "late")


def load_stats(folder: Path) -> list[dict[str, np.ndarray]]:
    """Every question file step 2 wrote into `folder`, in name order, each as a dict of arrays."""
    stats = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as arrays:
            stats.append(dict(arrays))
    return stats


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks from 0, tied values sharing the mean of their ranks."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def spearman(x: Any, y: Any) -> float | None:
    """Spearman's rank correlation; None with fewer than 2 points or when one side is constant."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1])


def segment_means(values: np.ndarray) -> np.ndarray:
    """Means over the first 25%, the middle 50% and the last 25% of a trace's tokens; NaN for an empty segment."""
    first, last = round(len(values) * 0.25), round(len(values) * 0.75)
    parts = (values[:first], values[first:last], values[last:])
    return np.array([part.mean() if len(part) else np.nan for part in parts], dtype=np.float64)


def question_profile(stats: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """One table row: the question's scores and, per measure, the median over its traces of the segment means."""
    scores = stats["scores"].astype(np.float64)
    profile: dict[str, Any] = {
        "id": str(stats["id"]),
        "domain": str(stats["domain"]),
        "n_drawn": len(scores),
        "scores": scores.tolist(),
        "mean_score": float(scores.mean()),
    }
    traces = [stats["episode"] == episode for episode in np.unique(stats["episode"])]
    for measure in MEASURES:
        per_trace = np.array([segment_means(stats[measure][trace]) for trace in traces])
        medians = [
            float(np.median(column[~np.isnan(column)])) if (~np.isnan(column)).any() else None
            for column in per_trace.T
        ]
        profile[measure] = dict(zip(SEGMENTS, medians, strict=True))
    return profile


def score_correlations(table: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Per measure and segment: Spearman's correlation over questions between the profile value and the mean score."""
    result: dict[str, dict[str, float | None]] = {}
    for measure in MEASURES:
        result[measure] = {}
        for segment in SEGMENTS:
            pairs = [(row[measure][segment], row["mean_score"]) for row in table if row[measure][segment] is not None]
            result[measure][segment] = spearman(*zip(*pairs, strict=True)) if pairs else None
    return result
