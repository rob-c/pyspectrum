"""Lifted from xrdroot's test suite: the tests that need no ROOT-facing class.

The host file, `tests/test_spectrum_fit.py`, exercises the same algorithms through the
`TSpectrum` classes; the ones here drive the engine directly, against the same
reference numbers ROOT printed.
"""

import math
from pathlib import Path

import numpy as np
import pytest
from pyrandom.contraction import CONTRACTS

from pyspectrum.fit import PeakSetup, fit
from pyspectrum.fitengine import FitSettings
from refmachine import roots
from spectrumfitrefs import CASES

N = 120

POSITIONS, AMPLITUDES = [19.0, 47.0, 60.0, 91.0], [60.0, 150.0, 40.0, 90.0]

def gaus(x: float, mean: float, sigma: float) -> float:
    """``TMath::Gaus(x, mean, sigma, kTRUE)``, as ROOT rounds it."""
    arg = (x - mean) / sigma
    return math.exp((-0.5 * arg) * arg) / (2.50662827463100024 * sigma)

def spectrum(background: bool = True) -> np.ndarray:
    """The spectrum ROOT fitted, added up as the macro added it."""
    out = []
    for i in range(N):
        v = 5.0 + 0.02 * i if background else 0.0
        v = v + 0.5 * ((i * 7) % 5)
        for mean, area in zip((20.3, 45.7, 61.2, 90.0), (400.0, 900.0, 300.0, 600.0), strict=False):
            v += area * gaus(i, mean, 2.5)
        out.append(v)
    return np.array(out)

def setup_for(background: bool, tails: bool, fixmode: int) -> PeakSetup:
    """The peaks as a case sets them: 1 fixes a position and an amplitude, 2 sigma."""
    setup = PeakSetup(list(POSITIONS), list(AMPLITUDES), [False, fixmode == 1, False, False],
                      [False, False, fixmode == 1, False])  # fmt: skip
    setup.init["sigma"], setup.fixed["sigma"] = 3.0, fixmode == 2
    if background:
        setup.init.update(a0=3.0, a1=0.01, a2=0.0)
        setup.fixed.update(a0=False, a1=False, a2=False)
    if tails:
        setup.init.update(t=0.1, b=1.5, s=0.05)
        setup.fixed.update(t=False, b=False, s=False)
    return setup

def found(result) -> list[float]:
    """A fit's numbers in the order the references keep them."""
    values, errors = result.values, result.errors
    out = [result.chi, values["sigma"][0], errors["sigma"][0]]
    for k in range(4):
        for kind in ("pos", "amp", "area"):
            out += [values[kind][k], errors[kind][k]]
    return out

@pytest.mark.parametrize("label", list(CASES))
def test_each_way_of_fitting_finds_what_root_finds(label):
    (stiefel, statistic, optim, power, taylor, background, tails, fixmode, iterations,
     alpha), tolerance, expected = CASES[label]  # fmt: skip
    settings = FitSettings(0, N - 1, iterations, alpha, statistic, optim, power, taylor)
    result = fit(spectrum(background), setup_for(background, tails, fixmode), settings, stiefel)
    assert found(result) == roots(expected, rel=tolerance)


def two_peaks() -> np.ndarray:
    """Sixty whole counts, as the macro on arm64 made them."""
    channels = np.arange(60)
    return np.array([
        int(1 + 90 * math.exp(-(((i - 20.3) / 4.4) ** 2))
            + 50 * math.exp(-(((i - 37.8) / 4.4) ** 2)) + i % 5)
        for i in channels.tolist()
    ], dtype=np.float64)  # fmt: skip


def fused_references() -> list[str]:
    path = Path(__file__).parent / "data" / "spectrum-fit-arm64-6.40.txt"
    return [line for line in path.read_text().splitlines() if not line.startswith("#")]


@pytest.mark.skipif(not CONTRACTS, reason="ROOT's numbers from a processor that fuses a*b+c")
@pytest.mark.parametrize("line", fused_references(), ids=lambda line: line.split()[0])
def test_where_multiply_adds_are_fused_every_fit_is_roots_to_the_bit(line):
    """The normal equations of these fits are so near singular that one rounding too many in a
    sum of products moves the answer in its third digit."""
    case, *numbers = line.split()
    statistic, optim, taylor, power, stiefel = (int(digit) for digit in case)
    setup = PeakSetup([21.0, 37.0], [80.0, 60.0], [False] * 2, [False] * 2)
    setup.init.update(sigma=4.0, t=0.05, b=2.0, s=0.01, a0=1.0, a1=0.01, a2=0.0001)
    setup.fixed = dict.fromkeys(setup.fixed, False)
    settings = FitSettings(0, 59, 7, 0.5, statistic, optim, power, taylor)
    result = fit(two_peaks(), setup, settings, bool(stiefel))
    values, errors = result.values, result.errors
    assert [
        result.chi, values["sigma"][0], errors["sigma"][0], values["pos"][0], errors["pos"][1],
        values["amp"][1], errors["amp"][0], values["area"][0], errors["area"][1],
        values["a0"][0], result.spectrum[30],
    ] == [float(number) for number in numbers]  # fmt: skip
