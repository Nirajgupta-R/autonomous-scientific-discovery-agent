
"""
Statistical evaluation utilities for scientific experiments.

Provides:
- Mean confidence intervals
- Independent Welch's t-test
- Paired t-test
- Cohen's d effect size
- Two-proportion z-test

These functions perform calculations only. The researcher must still
choose a statistically appropriate test for the experimental design.
"""

from collections.abc import Sequence
import math

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest


def _validate_sample(
    values: Sequence[float],
    name: str,
    minimum_size: int = 2,
) -> np.ndarray:
    """Validate and convert a numeric sample."""
    try:
        sample = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values.") from error

    if sample.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if len(sample) < minimum_size:
        raise ValueError(
            f"{name} must contain at least {minimum_size} observations."
        )

    if not np.all(np.isfinite(sample)):
        raise ValueError(f"{name} contains non-finite values.")

    return sample


def mean_confidence_interval(
    values: Sequence[float],
    confidence_level: float = 0.95,
) -> dict:
    """Calculate the sample mean and its t-based confidence interval."""
    sample = _validate_sample(values, "values")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    mean = float(np.mean(sample))
    standard_error = float(stats.sem(sample))
    degrees_freedom = len(sample) - 1

    critical_value = float(
        stats.t.ppf(
            (1 + confidence_level) / 2,
            degrees_freedom,
        )
    )

    margin = critical_value * standard_error

    return {
        "mean": mean,
        "confidence_level": confidence_level,
        "confidence_interval": (
            mean - margin,
            mean + margin,
        ),
        "sample_size": len(sample),
    }


def cohens_d(
    group_a: Sequence[float],
    group_b: Sequence[float],
) -> float:
    """
    Calculate Cohen's d using pooled standard deviation.

    This version is intended for two independent samples.
    """
    a = _validate_sample(group_a, "group_a")
    b = _validate_sample(group_b, "group_b")

    pooled_variance = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / (len(a) + len(b) - 2)

    if pooled_variance == 0:
        raise ValueError(
            "Cohen's d is undefined when pooled variance is zero."
        )

    pooled_std = math.sqrt(float(pooled_variance))

    return float((np.mean(a) - np.mean(b)) / pooled_std)


def independent_t_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    confidence_level: float = 0.95,
) -> dict:
    """
    Perform Welch's independent two-sample t-test.

    Welch's test does not assume equal population variances.
    The confidence interval is for mean(group_a) - mean(group_b).
    """
    a = _validate_sample(group_a, "group_a")
    b = _validate_sample(group_b, "group_b")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    test = stats.ttest_ind(
        a,
        b,
        equal_var=False,
        alternative="two-sided",
    )

    difference = float(np.mean(a) - np.mean(b))
    variance_a = float(np.var(a, ddof=1))
    variance_b = float(np.var(b, ddof=1))

    component_a = variance_a / len(a)
    component_b = variance_b / len(b)

    standard_error = math.sqrt(component_a + component_b)

    denominator = (
        (component_a ** 2) / (len(a) - 1)
        + (component_b ** 2) / (len(b) - 1)
    )

    if denominator == 0:
        raise ValueError(
            "Welch degrees of freedom cannot be calculated."
        )

    degrees_freedom = (
        (component_a + component_b) ** 2
    ) / denominator

    critical_value = float(
        stats.t.ppf(
            (1 + confidence_level) / 2,
            degrees_freedom,
        )
    )

    margin = critical_value * standard_error

    return {
        "test": "Welch independent t-test",
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "mean_difference": difference,
        "confidence_level": confidence_level,
        "confidence_interval": (
            difference - margin,
            difference + margin,
        ),
        "degrees_of_freedom": float(degrees_freedom),
        "effect_size_cohens_d": cohens_d(a, b),
        "sample_sizes": (len(a), len(b)),
    }


def paired_t_test(
    before: Sequence[float],
    after: Sequence[float],
    confidence_level: float = 0.95,
) -> dict:
    """
    Perform a paired t-test.

    The confidence interval is for mean(after - before).
    """
    a = _validate_sample(before, "before")
    b = _validate_sample(after, "after")

    if len(a) != len(b):
        raise ValueError(
            "Paired samples must have equal lengths."
        )

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    differences = b - a

    if np.all(differences == differences[0]):
        if differences[0] == 0:
            return {
                "test": "Paired t-test",
                "statistic": 0.0,
                "p_value": 1.0,
                "mean_difference": 0.0,
                "confidence_level": confidence_level,
                "confidence_interval": (0.0, 0.0),
                "sample_size": len(differences),
            }

        return {
            "test": "Paired t-test",
            "statistic": (
                math.inf if differences[0] > 0 else -math.inf
            ),
            "p_value": 0.0,
            "mean_difference": float(np.mean(differences)),
            "confidence_level": confidence_level,
            "confidence_interval": (
                float(np.mean(differences)),
                float(np.mean(differences)),
            ),
            "sample_size": len(differences),
        }

    test = stats.ttest_rel(a, b, alternative="two-sided")

    mean_difference = float(np.mean(differences))
    standard_error = float(stats.sem(differences))
    degrees_freedom = len(differences) - 1

    critical_value = float(
        stats.t.ppf(
            (1 + confidence_level) / 2,
            degrees_freedom,
        )
    )

    margin = critical_value * standard_error

    return {
        "test": "Paired t-test",
        "statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "mean_difference": mean_difference,
        "confidence_level": confidence_level,
        "confidence_interval": (
            mean_difference - margin,
            mean_difference + margin,
        ),
        "sample_size": len(differences),
    }


def two_proportion_z_test(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
) -> dict:
    """
    Compare two independent proportions using a two-sided z-test.

    The confidence interval uses an unpooled normal approximation
    for proportion_a - proportion_b.
    """
    values = (successes_a, total_a, successes_b, total_b)

    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in values
    ):
        raise ValueError("Counts must be integers.")

    if total_a <= 0 or total_b <= 0:
        raise ValueError("Group totals must be positive.")

    if not 0 <= successes_a <= total_a:
        raise ValueError("successes_a must be between 0 and total_a.")

    if not 0 <= successes_b <= total_b:
        raise ValueError("successes_b must be between 0 and total_b.")

    counts = np.array([successes_a, successes_b])
    totals = np.array([total_a, total_b])

    statistic, p_value = proportions_ztest(
        count=counts,
        nobs=totals,
        alternative="two-sided",
    )

    proportion_a = successes_a / total_a
    proportion_b = successes_b / total_b
    difference = proportion_a - proportion_b

    standard_error = math.sqrt(
        proportion_a * (1 - proportion_a) / total_a
        + proportion_b * (1 - proportion_b) / total_b
    )

    critical_value = float(stats.norm.ppf(0.975))
    margin = critical_value * standard_error

    return {
        "test": "Two-proportion z-test",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "proportion_a": proportion_a,
        "proportion_b": proportion_b,
        "difference": difference,
        "confidence_level": 0.95,
        "confidence_interval": (
            difference - margin,
            difference + margin,
        ),
        "sample_sizes": (total_a, total_b),
    }
