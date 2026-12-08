"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum_fit_refusals.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

from pyspectrum.fit import _held


def test_each_kind_of_parameter_is_held_where_root_holds_it():
    assert [_held("amp", v, (0, 9)) for v in (-1.0, 2.0)] == [0.0, 2.0]
    assert [_held("pos", v, (0, 9)) for v in (-1.0, 4.5, 10.0)] == [0.0, 4.5, 9.0]
    assert [_held("sigma", v, (0, 9)) for v in (0.0, 2.0)] == [0.001, 2.0]
    assert [_held("b", v, (0, 9)) for v in (-0.0001, 0.0001, 0.5)] == [-0.001, 0.001, 0.5]
    assert _held("t", -3.0, (0, 9)) == -3.0

