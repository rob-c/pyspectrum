"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum_deconvolution.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

import numpy as np

from pyspectrum.gold import Response, response_of


def test_a_response_is_read_to_its_last_non_zero_channel_and_its_first_highest():
    found = response_of(np.array([0.0, 2.0, 5.0, 5.0, 1.0, 0.0]))
    assert isinstance(found, Response)
    assert (found.length, found.area, found.position) == (5, 13.0, 2)
    assert Response(np.array([-1.0, 0.0])).position == 0

