"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum_background.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

import numpy as np

from pyspectrum.background import background
from spectrumcases import reference, y64


def test_the_smoothing_window_is_not_checked_when_there_is_no_smoothing():
    assert background(y64(), 6, True, 2, False, 4, False).tolist() == reference()["bg 1 0 0 3 0"]

def test_a_compton_edge_the_background_never_meets_again_runs_to_the_last_channel():
    from pyspectrum.edges import compton_edges

    spectrum = np.array([0.0, 0.0, 10.0, 20.0, 30.0, 40.0])
    clipped = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    scale = 4.0 / 100.0
    expected = [0.0, 0.0, scale * 10.0, scale * 30.0, scale * 60.0, scale * 100.0]
    assert compton_edges(clipped, spectrum).tolist() == expected

