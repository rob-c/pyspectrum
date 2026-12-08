"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum2.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

import numpy as np

from pyspectrum.search2 import _centroid


def test_a_plane_centroid_is_kept_inside_the_plane():
    assert _centroid(np.array([0.0, 1.0, 1.0, 1.0]), 1, 2, 5) == 0.0
    assert _centroid(np.array([1.0, 1.0, 1.0, 0.0]), 2, -9, 5) == 4.0

def test_roots_copy_for_the_chain_stops_at_the_end_of_its_working_row():
    """A plane more than eight times as wide as it is tall copies past the end of ROOT's
    working row - which in C++ is memory not its own - and here stops there."""
    from pyspectrum.prepare2 import through_rows

    values = np.arange(40.0).reshape(20, 2)
    read, base = through_rows(values, values + 100)
    assert read.tolist() == [[0.0, 0.0]] * 20
    assert base.tolist() == (values + 100).tolist()

