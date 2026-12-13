"""Sums of products as a compiler that fuses them makes them, however the machine comes by it."""

import numpy as np
import pytest

from pyspectrum import sums

#: A product and then itself taken away: what rounding it lost is left where it was added
#: unrounded, and nothing at all where it was not.
STEPS = np.arange(1.0, 8.0)
ONE, OTHER = 1.0 + STEPS / 2.0**30, 1.0 - STEPS / 2.0**29
HEADS, LASTS = np.stack([ONE, ONE]), np.stack([OTHER, -OTHER])


def test_a_processor_that_fuses_rounds_each_step_of_the_sum_once(monkeypatch):
    monkeypatch.setattr(sums, "CONTRACTS", True)
    fused = sums.fused_sum(HEADS, LASTS)
    assert np.array_equal(fused, sums._worked_sum(HEADS, LASTS))
    by_hand = [sums.fma(e, -o, e * o) for e, o in zip(ONE, OTHER, strict=True)]
    assert fused.tolist() == by_hand
    assert np.all(fused != 0.0)


def test_where_numpy_does_not_fuse_the_rounding_is_worked_out(monkeypatch):
    expected = sums._worked_sum(HEADS, LASTS)
    monkeypatch.setattr(sums, "CONTRACTS", True)
    monkeypatch.setattr(sums, "_complex_fuses", lambda: False)
    assert np.array_equal(sums.fused_sum(HEADS, LASTS), expected)


def test_a_processor_that_does_not_fuse_rounds_the_products_too(monkeypatch):
    monkeypatch.setattr(sums, "CONTRACTS", False)
    assert sums.fused_sum(HEADS, LASTS).tolist() == [0.0] * 7


@pytest.mark.parametrize("contracts", [True, False])
def test_one_column_is_summed_as_many_are_and_no_rows_make_nought(contracts, monkeypatch):
    monkeypatch.setattr(sums, "CONTRACTS", contracts)
    whole = sums.fused_sum(HEADS, LASTS)
    assert [sums.fused_sum(HEADS[:, [n]], LASTS[:, [n]])[0] for n in range(7)] == whole.tolist()
    assert sums.fused_sum(np.zeros((0, 3)), np.zeros((0, 3))).tolist() == [0.0, 0.0, 0.0]
