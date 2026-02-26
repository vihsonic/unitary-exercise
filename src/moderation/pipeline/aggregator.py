"""Score aggregation — pure functions.

Converts raw per-model category scores into a single ``RiskLevel`` per model
by averaging the scores and applying configurable thresholds.
"""

from dataclasses import dataclass

from moderation.schemas import RiskLevel


@dataclass(frozen=True)
class Thresholds:
    """Boundary values that separate risk levels.

    Scores below ``low`` are classified as *low*, scores below ``high``
    (but >= ``low``) as *medium*, and anything >= ``high`` as *high*.
    """

    low: float = 0.3
    high: float = 0.6


DEFAULT_THRESHOLDS = Thresholds()


def classify_score(score: float, thresholds: Thresholds = DEFAULT_THRESHOLDS) -> RiskLevel:
    """Map a numeric score to a ``RiskLevel``."""
    if score < thresholds.low:
        return RiskLevel.LOW
    if score < thresholds.high:
        return RiskLevel.MEDIUM
    return RiskLevel.HIGH


def aggregate(
    model_results: dict[str, dict[str, float]],
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> dict[str, RiskLevel]:
    """Aggregate detailed model scores into per-model risk levels.

    For each model the category scores are averaged and then classified
    using the provided *thresholds*.

    Parameters
    ----------
    model_results:
        Mapping of ``{model_name: {category: score, ...}}``.
    thresholds:
        The boundary values used for classification.

    Returns
    -------
    dict[str, RiskLevel]
        ``{model_name: RiskLevel}``
    """
    result: dict[str, RiskLevel] = {}
    for model_name, scores in model_results.items():
        avg = sum(scores.values()) / len(scores) if scores else 0.0
        result[model_name] = classify_score(avg, thresholds)
    return result
