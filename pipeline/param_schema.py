"""
pipeline/param_schema.py
------------------------
Single-variable morphology search space.

Design variable:
    link_length  — shared thigh/calf length  [L_MIN, L_MAX]
"""

from __future__ import annotations
from typing import Dict, Any
import random

# ── Bounds ──────────────────────────────────────────────────────────
L_MIN = 0.10
L_MAX = 0.50

BOUNDS = {
    "link_length": {"min": L_MIN, "max": L_MAX},
}


# ── Validation ──────────────────────────────────────────────────────
def validate_params(params: Dict[str, Any]) -> bool:
    try:
        L = params["link_length"]
        return L_MIN <= L <= L_MAX
    except Exception:
        return False


# ── Sampling ────────────────────────────────────────────────────────
def make_params(seed: int | None = None) -> Dict[str, Any]:
    if seed is not None:
        random.seed(seed)
    L = random.uniform(L_MIN, L_MAX)
    params = {"link_length": round(L, 3)}
    assert validate_params(params)
    return params


# ── Self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Self-test: param_schema ===")
    for i in range(5):
        p = make_params(i)
        assert validate_params(p)
        print(f"  [Sample {i}] {p}")
    print("All samples valid ✅")