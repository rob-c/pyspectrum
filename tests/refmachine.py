"""References ROOT printed on one machine: to the bit there, to a stated tolerance elsewhere.

The spectrum references were printed by a C++ macro on macOS x86-64, whose C
library rounded ``sin`` and ``cos`` twiddle factors its own way; other machines
round some of them differently in the last place. On the machine the references
came from a value is expected exactly; elsewhere it is held to the tolerance
each test states.
"""

from __future__ import annotations

import os
import platform
import sys
from typing import Any

import pytest

__all__ = ["ROOTS_MACHINE", "roots"]

#: Whether this is the kind of machine the references were printed on.
ROOTS_MACHINE = (
    sys.platform == "darwin"
    and platform.machine() == "x86_64"
    and not os.environ.get("XRDROOT_TEST_OTHER_MACHINE")
)


def roots(expected: Any, **tolerance: float) -> Any:
    """``expected`` itself on the reference machine, else ``pytest.approx`` with the
    tolerances given."""
    return expected if ROOTS_MACHINE else pytest.approx(expected, **tolerance)
