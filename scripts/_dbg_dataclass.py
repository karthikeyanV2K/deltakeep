"""Reproduce the dataclass failure in isolation."""
from dataclasses import dataclass


@dataclass
class A:
    x: float = 0.4
    d: dict = None


print("A ok:", A())

try:
    from typing import Dict, Optional

    @dataclass
    class B:
        x: float = 0.4
        d: Dict[str, float] = None

    print("B ok:", B())
except Exception as e:
    print("B FAILED:", type(e).__name__, e)

try:
    @dataclass
    class C:
        x: float = 0.4
        d: dict | None = None

    print("C ok:", C())
except Exception as e:
    print("C FAILED:", type(e).__name__, e)

import sys
print("python:", sys.version)
