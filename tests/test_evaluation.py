
import pytest

from backend.evaluation.statistical_tests import (
    mean_confidence_interval,
    cohens_d,
    independent_t_test,
    paired_t_test,
    two_proportion_z_test,
)


def test_invalid_confidence_level():
    with pytest.raises(ValueError):
        mean_confidence_interval(
            [1, 2, 3],
            confidence_level=1.5,
        )

def test_cohens_d():
    result = cohens_d([1, 2, 3, 4], [5, 6, 7, 8])
    assert result < 0


def test_independent_t_test():
    result = independent_t_test([1, 2, 3, 4], [5, 6, 7, 8])
    assert "p_value" in result
    assert 0 <= result["p_value"] <= 1
    assert "confidence_interval" in result


def test_paired_t_test():
    result = paired_t_test([10, 12, 14, 16], [12, 14, 16, 18])
    assert "p_value" in result
    assert result["mean_difference"] == pytest.approx(2.0)


def test_paired_t_test_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_t_test([1, 2, 3], [2, 3])


def test_two_proportion_z_test():
    result = two_proportion_z_test(80, 100, 60, 100)
    assert "p_value" in result
    assert 0 <= result["p_value"] <= 1


def test_invalid_confidence_level():
    with pytest.raises(ValueError):
        mean_confidence_interval(
            [1, 2, 3],
            confidence_level=1.5,
        )

def test_non_finite_sample_values():
    with pytest.raises(ValueError):
        mean_confidence_interval([1, 2, float("nan")])


def test_cohens_d_rejects_zero_variance():
    with pytest.raises(ValueError):
        cohens_d([5, 5, 5], [5, 5, 5])


def test_two_proportion_rejects_invalid_counts():
    with pytest.raises(ValueError):
        two_proportion_z_test(110, 100, 50, 100)
