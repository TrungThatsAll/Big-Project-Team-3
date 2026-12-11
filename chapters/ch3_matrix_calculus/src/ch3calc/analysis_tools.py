"""Công cụ khảo sát cho Bài 3: sai số tương đối của đạo hàm số theo delta."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array

from .numerical import numerical_gradient


def _norm2(v: np.ndarray) -> float:
    """Chuẩn Euclid tự cài (không dùng np.linalg.norm): sqrt(sum v_i^2)."""
    return float(np.sqrt(np.sum(np.asarray(v, dtype=np.float64) ** 2)))


def error_vs_delta(f: Callable[[np.ndarray], float], grad_exact: Callable[[np.ndarray], np.ndarray],
                   x: np.ndarray, deltas: np.ndarray, method: str = "central") -> np.ndarray:
    """Sai số tương đối ||g_số - g_đúng|| / ||g_đúng|| ứng với từng delta.
    Độ phức tạp: O(k n) lần gọi f cho k bước delta và n biến.
    """
    x = finite_array(x, "x")
    exact = finite_array(grad_exact(x.copy()), "gradient đúng")
    if exact.shape != x.shape:
        raise ValueError("gradient đúng phải cùng shape x")
    deltas = finite_array(deltas, "deltas")
    if deltas.ndim != 1 or np.any(deltas <= 0):
        raise ValueError("deltas phải là vector số dương")
    nrm = _norm2(exact)
    if nrm == 0.0:
        raise ValueError("gradient đúng bằng 0, không tính được sai số tương đối")
    return np.array([_norm2(numerical_gradient(f, x, float(d), method) - exact) / nrm
                     for d in deltas])
