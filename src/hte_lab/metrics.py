"""Metrics for evaluating reaction-optimization campaigns.

A campaign tests reactions one batch at a time. The question these metrics
answer is how many of the best reactions in the whole search space the
campaign has already found.
"""

import math
from collections.abc import Iterable, Sequence


def top_indices(yields: Sequence[float], fraction: float = 0.05) -> set[int]:
    """Return indices of the highest-yielding reactions.

    Args:
        yields: Yields of all reactions in the search space, in percent.
        fraction: Share of the search space treated as "top", in (0, 1].

    Returns:
        Indices of the ``ceil(fraction * len(yields))`` best reactions.
        Ties are broken by the lower index.

    Raises:
        ValueError: If ``yields`` is empty, contains a non-finite value,
            or ``fraction`` is outside (0, 1].
    """
    if not yields:
        raise ValueError("yields must not be empty")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if not all(math.isfinite(y) for y in yields):
        raise ValueError("yields must be finite numbers")

    n_top = math.ceil(fraction * len(yields))
    ranked = sorted(range(len(yields)), key=lambda i: (-yields[i], i))
    return set(ranked[:n_top])


def top_fraction_recall(
    yields: Sequence[float],
    tested: Iterable[int],
    fraction: float = 0.05,
) -> float:
    """Share of the top reactions that a campaign has already tested.

    Args:
        yields: Yields of all reactions in the search space, in percent.
        tested: Indices of reactions tested so far; repeats are ignored.
        fraction: Share of the search space treated as "top", in (0, 1].

    Returns:
        A value from 0.0 (none of the top reactions found) to 1.0 (all found).

    Raises:
        ValueError: If an index in ``tested`` is outside the search space,
            or for the reasons listed in :func:`top_indices`.
    """
    top = top_indices(yields, fraction)
    tested_set = set(tested)
    if any(not 0 <= i < len(yields) for i in tested_set):
        raise ValueError("tested contains an index outside the search space")

    return len(top & tested_set) / len(top)
