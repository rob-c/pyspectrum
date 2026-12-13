"""Sums of products added term by term, as ROOT's inner loops add them, for every output at once.

A deconvolution's inner loop is ``lda = lda + ldb * ldc`` over a kernel, from
zero, for each channel in turn. Stacking each channel's products as a column
and letting NumPy accumulate down the columns adds them in the same order
from the same first term - ``np.add.accumulate`` is sequential, where
``np.sum`` pairs terms up - so each channel's sum is ROOT's to the last bit,
at array speed.
"""

from __future__ import annotations

from functools import cache as cache
from typing import Any as Any

import numpy as np
from pyrandom.contraction import CONTRACTS as CONTRACTS
from pyrandom.contraction import fma as fma

from .clipping import Array as Array

__all__ = ["fused_sum", "gather", "ordered_sum", "padded"]


def padded(values: Array) -> Array:
    """``values`` with a zero after the last, which an index of ``len(values)`` picks."""
    return np.concatenate([values, [0.0]])


def gather(size: int, rows: Any, columns: Any) -> np.ndarray[Any, np.dtype[np.intp]]:
    """``rows + columns`` as indices into an array of ``size``, those outside it at ``size``.

    An index at ``size`` picks the zero :func:`padded` adds: a term the C++
    leaves out, which adding 0.0 in its place does to the last bit.
    """
    found = np.add.outer(np.asarray(rows), np.asarray(columns))
    return np.where((found >= 0) & (found < size), found, size).astype(np.intp)


def ordered_sum(products: Array, axis: int = 0) -> Array:
    """The sum along ``axis`` of ``products`` - never empty - added in order from the first."""
    return np.asarray(np.take(np.add.accumulate(products, axis=axis), -1, axis=axis))


def fused_sum(heads: Array, lasts: Array) -> Array:
    """``total += head * last`` down the columns, from nought, as compiled C++ adds it.

    The compiler makes one multiply-add of such a statement where the processor has one, as
    arm64 does: the product is not rounded on its own. Elsewhere it is, and then the sum is
    :func:`ordered_sum`'s.
    """
    heads, lasts = np.broadcast_arrays(heads, lasts)
    if not CONTRACTS:
        return ordered_sum(np.concatenate([np.zeros((1, heads.shape[1])), heads * lasts]))
    return _complex_sum(heads, lasts) if _complex_fuses() else _worked_sum(heads, lasts)


def _worked_sum(heads: Array, lasts: Array) -> Array:
    """:func:`fused_sum` with each row's rounding worked out: right on any machine, and slow."""
    total = np.zeros(heads.shape[1])
    for head, last in zip(heads, lasts, strict=True):
        total = fma(head, last, total)
    return total


def _complex_sum(heads: Array, lasts: Array) -> Array:
    """:func:`fused_sum` by NumPy's complex multiply, whose real part is a multiply-add.

    ``(a - ci)(b + i)`` has the real part ``a * b + c * 1``, and where the processor fuses,
    NumPy's loop for it rounds that once. It is not a thing NumPy promises, so it is used only
    where :func:`_complex_fuses` has seen it; nor does it hold for a single element, which is
    why there are never fewer than two columns here.
    """
    rows, columns = heads.shape
    left, right = np.zeros((2, rows, max(columns, 2)), dtype=np.complex128)
    left.real[:, :columns], right.real[:, :columns], right.imag[:] = heads, lasts, 1.0
    total, minus = np.zeros(max(columns, 2), dtype=np.complex128), left.imag
    with np.errstate(all="ignore"):
        for row in range(rows):
            np.negative(total.real, out=minus[row])
            np.multiply(left[row], right[row], out=total)
    return total.real[:columns].copy()


@cache
def _complex_fuses() -> bool:
    """Whether :func:`_complex_sum` rounds once here, asked of sums that tell - a product and
    then itself taken away, which leaves what rounding it lost, or nothing where that was
    rounded too - in rows of every length a vector loop may take differently."""
    steps = np.arange(1.0, 41.0)
    one, other = 1.0 + steps / 2.0**30, 1.0 - steps / 2.0**29
    heads, lasts = np.stack([one, one]), np.stack([other, -other])
    return all(
        np.array_equal(_complex_sum(heads[:, :n], lasts[:, :n]),
                       _worked_sum(heads[:, :n], lasts[:, :n]))
        for n in range(1, len(steps) + 1)
    )  # fmt: skip
