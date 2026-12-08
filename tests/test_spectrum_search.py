"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum_search.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

import numpy as np

from pyspectrum.extend import left_slope
from pyspectrum.search import _centroid, _insert


def test_the_padding_continues_a_falling_start_and_never_a_rising_one():
    assert left_slope(np.array([9.0, 7.0, 5.0, 3.0]), 1.0) == -2.0
    assert left_slope(np.array([1.0, 2.0, 3.0]), 1.0) == 0.0
    assert left_slope(np.array([9.0, 7.0]), 0.5) == 0.0

def test_a_centroid_is_kept_inside_the_spectrum():
    assert _centroid(np.array([0.0, 1.0, 1.0, 1.0]), 1, 2, 5) == 0.0
    assert _centroid(np.array([1.0, 1.0, 1.0, 0.0]), 2, -9, 5) == 4.0

def test_a_peak_lower_than_every_kept_one_is_dropped_when_every_place_is_taken():
    positions = [1.0, 2.0]
    _insert(positions, 3.0, np.array([0.0, 5.0, 4.0, 1.0]), 0, 2)
    assert positions == [1.0, 2.0]
    _insert(positions, 3.0, np.array([0.0, 5.0, 4.0, 9.0]), 0, 2)
    assert positions == [3.0, 1.0]

