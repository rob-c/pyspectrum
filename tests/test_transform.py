"""Every transform, filter and enhancement, against the numbers the C++ macro printed.

The references are ROOT 6.40.04's, printed as hex floats on macOS x86-64
(``data/spectrum-transform-6.40.txt``). On that machine each is exact; on
another the C library's ``sin`` and ``cos`` may round a twiddle factor the
other way in the last place, and a coefficient that cancels to nothing by as
much absolutely, so ``1e-12`` either way holds it.

The 1-D source is a 64-channel ramp of which a size-16 transform reads the
first 16 channels; the 2-D source is 4 rows of 16 channels of which a 4x8
transform reads the first 4x8. What a transform hands back is as wide as its
kind makes it - the imaginary Fourier kinds twice the rest - and the reference
lines record what the C++ wrote into a destination it had made room for, so a
narrower result sits at the front of the line with zeros behind it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyspectrum.transform import Settings, enhance, filter_zonal, transform
from pyspectrum.transform2 import Settings2, enhance2, filter_zonal2, transform2
from refmachine import roots

DATA = Path(__file__).parent / "data"


def _cases(name: str) -> list[tuple[str, int, int, int, list[float]]]:
    """Each line of a reference file: the operation, kind, degree, direction and the numbers."""
    found = []
    for line in (DATA / name).read_text().splitlines():
        if line.startswith("#"):
            continue
        op, kind, degree, direction, *numbers = line.split()
        values = [float.fromhex(number) for number in numbers]
        found.append((op, int(kind), int(degree), int(direction), values))
    return found


ONE = _cases("spectrum-transform-6.40.txt")
TWO = _cases("spectrum2-transform-6.40.txt")
SOURCE = np.array([((i * 7) % 11) + 0.25 * i + 1 for i in range(64)])
SOURCE2 = np.array(
    [[((i * 7 + j * 3) % 11) + 0.25 * i + 0.5 * j + 1 for j in range(16)] for i in range(4)]
)


def _close(expected: list[float]) -> object:
    return roots(expected, rel=1e-12, abs=1e-12)


def _written(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The values at the front of a zeroed destination of ``shape``, as the C++ pointer writes."""
    out = np.zeros(shape)
    taken = [min(o, w) for o, w in zip(values.shape, shape, strict=True)]
    out[tuple(slice(0, n) for n in taken)] = values[tuple(slice(0, n) for n in taken)]
    return out


@pytest.mark.parametrize("case", ONE, ids=lambda case: " ".join(map(str, case[:4])))
def test_every_1d_transform_filter_and_enhancement_writes_the_printed_numbers(case):
    op, kind, degree, direction, expected = case
    if op == "T":
        settings = Settings(16, kind=kind, degree=degree, direction=direction)
        out = transform(settings, SOURCE)
    elif op == "Q":
        # ``Transform`` called twice on one settings: the first doubles a cosine's or
        # sine's size, and the second transforms 32 channels with the 16-channel
        # answer's settings - the quirk the reference pins.
        settings = Settings(16, kind=kind, degree=degree, direction=direction)
        transform(settings, SOURCE)
        out = transform(settings, SOURCE)
    else:
        settings = Settings(16, kind=kind, degree=degree, direction=direction,
                           xmin=4, xmax=11, filter_coeff=0.5, enhance_coeff=2.0)
        out = (filter_zonal if op == "F" else enhance)(settings, SOURCE)
    assert _written(np.asarray(out), (len(expected),)).tolist() == _close(expected)


@pytest.mark.parametrize("case", TWO, ids=lambda case: " ".join(map(str, case[:4])))
def test_every_2d_transform_filter_and_enhancement_writes_the_printed_numbers(case):
    op, kind, degree, direction, expected = case
    if op == "T":
        settings = Settings2(4, 8, kind=kind, degree=degree, direction=direction)
        out = transform2(settings, SOURCE2)
    else:
        settings = Settings2(4, 8, kind=kind, degree=degree, direction=direction,
                            xmin=1, xmax=2, ymin=2, ymax=6, filter_coeff=0.5, enhance_coeff=2.0)
        out = (filter_zonal2 if op == "F" else enhance2)(settings, SOURCE2)
    width = len(expected) // 4
    assert _written(np.asarray(out), (4, width)).ravel().tolist() == _close(expected)
