import math

import pytest

from services.market_data import get_24h_change


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), "inf", "-inf"])
def test_daily_change_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="Invalid change24h"):
        get_24h_change({"change24h": value})


@pytest.mark.parametrize("value, expected", [(2.5, 2.5), ("-3.25", -3.25), (0, 0.0)])
def test_daily_change_accepts_finite_numeric_values(value, expected):
    assert get_24h_change({"change24h": value}) == pytest.approx(expected)


def test_daily_change_rejects_missing_value():
    with pytest.raises(ValueError, match="missing change24h"):
        get_24h_change({})
