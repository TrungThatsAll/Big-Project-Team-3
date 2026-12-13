"""Công cụ khảo sát cho Bài 3: sai số tương đối của đạo hàm số theo delta."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array

from .numerical import numerical_gradient


def _norm2(v: np.ndarray) -> float:
    """Chuẩn Euclid tự cài: scale * sqrt(sum((v/scale)^2)); O(n).

    Parameters
    ----------
    v : array_like, shape bất kỳ; số thực hữu hạn, không rỗng
        Tham số theo công thức ở trên.

    Returns
    -------
    float, chuẩn Euclid của các phần tử

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(N).
    """
    v = finite_array(v, "v")
    scale = float(np.max(np.abs(v)))
    if scale == 0.0:
        return 0.0
    return float(scale * np.sqrt(np.sum((v / scale) ** 2)))


def error_vs_delta(f: Callable[[np.ndarray], float], grad_exact: Callable[[np.ndarray], np.ndarray],
                   x: np.ndarray, deltas: np.ndarray, method: str = "central") -> np.ndarray:
    """Sai số tương đối ||g_số - g_đúng|| / ||g_đúng|| ứng với từng delta.

    Parameters
    ----------
    f : callable, nhận mảng x và trả scalar hữu hạn
        Tham số theo công thức ở trên.
    grad_exact : callable, nhận x và trả gradient cùng shape x
        Tham số theo công thức ở trên.
    x : array_like, shape bất kỳ; số thực hữu hạn, không rỗng
        Tham số theo công thức ở trên.
    deltas : array_like, shape (k,), số thực hữu hạn
        Tham số theo công thức ở trên.
    method : str, 'central' hoặc 'forward'
        Chọn công thức sai phân.

    Returns
    -------
    ndarray, shape (k,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.
        Chuẩn gradient đúng bằng 0 hoặc delta không dương.

    Complexity
    ----------
    O(kn) lần gọi f, n là số phần tử x.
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
