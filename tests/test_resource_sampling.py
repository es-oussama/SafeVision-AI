"""Resource evidence uses explicit scales and never fabricates a first CPU rate."""
import math

import pytest

from scripts.sample_runtime_resources import cpu_percentages


def test_two_busy_logical_cpus_are_200_percent_one_core_and_25_percent_eight_core_machine():
    assert cpu_percentages(10., 12., 1., 8) == pytest.approx((200., 25.))


@pytest.mark.parametrize("previous,current,elapsed", [
    (None, 12., 1.), (12., 10., 1.), (10., 12., 0.), (10., 12., -1.),
    (10., math.inf, 1.), (10., 12., math.nan)])
def test_absent_reset_or_invalid_cpu_interval_stays_unavailable(previous, current, elapsed):
    assert cpu_percentages(previous, current, elapsed, 8) == (None, None)
