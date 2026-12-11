"""Đạo hàm số: gradient, Jacobian, Hessian (Chương 3, Bài 1 và Bài 3).

Quy ước lớp: grad f (f: R^n -> R^m) là ma trận n x m, cột j là gradient của f_j.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array, scalar_value


def _check_delta(delta: float) -> None:
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError(f"delta phải là số dương hữu hạn, nhận {delta!r}")


def _check_point(x: np.ndarray) -> np.ndarray:
    arr = finite_array(x, "x")
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError("x phải là mảng không rỗng có ít nhất 1 chiều")
    return arr.copy()                                  # bản sao: không sửa x của người gọi


def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5,
                       method: str = "central") -> np.ndarray:
    """Gradient số của f: R^n -> R (x có thể là mảng bất kỳ shape, kết quả cùng shape).

    central: df/dx_i ~ [f(x + d e_i) - f(x - d e_i)] / (2d)   sai số O(d^2)
    forward: df/dx_i ~ [f(x + d e_i) - f(x)] / d               sai số O(d)
    Độ phức tạp: 2n (central) hoặc n+1 (forward) lần gọi f.
    """
    if method not in ("central", "forward"):
        raise ValueError(f"method phải là 'central' hoặc 'forward', nhận {method!r}")
    _check_delta(delta)
    base = _check_point(x)
    grad = np.zeros_like(base)
    f0 = scalar_value(f(base.copy())) if method == "forward" else 0.0
    for idx in np.ndindex(base.shape):
        plus = base.copy(); plus[idx] += delta
        if method == "central":
            minus = base.copy(); minus[idx] -= delta
            grad[idx] = (scalar_value(f(plus)) - scalar_value(f(minus))) / (2.0 * delta)
        else:
            grad[idx] = (scalar_value(f(plus)) - f0) / delta
    return grad


def numerical_jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                       delta: float = 1e-5) -> np.ndarray:
    """Đạo hàm số của f: R^n -> R^m theo quy ước lớp: trả ma trận n x m (hàng i = d f / d x_i).
    Độ phức tạp: 2n+1 lần gọi f, O(nm) lưu kết quả.
    """
    _check_delta(delta)
    base = _check_point(x)
    if base.ndim != 1:
        raise ValueError("numerical_jacobian chỉ nhận x 1 chiều")
    n = base.shape[0]
    expected = finite_array(f(base.copy()), "f(x)")
    if expected.ndim != 1:
        raise ValueError("f(x) phải là vector 1 chiều")
    rows = []
    for i in range(n):
        plus = base.copy(); plus[i] += delta
        minus = base.copy(); minus[i] -= delta
        fp, fm = finite_array(f(plus), "f(x+delta)"), finite_array(f(minus), "f(x-delta)")
        if fp.shape != expected.shape or fm.shape != expected.shape:
            raise ValueError("shape đầu ra f phải cố định")
        d = (fp - fm) / (2.0 * delta)
        rows.append(d)
    return np.vstack(rows)


def numerical_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-4) -> np.ndarray:
    """Hessian số của f: R^n -> R bằng sai phân trung tâm bậc hai (đối xứng theo cách tính).

    H_ij ~ [f(x+d ei+d ej) - f(x+d ei-d ej) - f(x-d ei+d ej) + f(x-d ei-d ej)] / (4 d^2)
    Mặc định delta=1e-4 (lớn hơn gradient) vì chia cho d^2 làm sai số làm tròn nở ra ~ eps/d^2.
    Độ phức tạp O(n^2) lần gọi f.
    """
    _check_delta(delta)
    base = _check_point(x)
    if base.ndim != 1:
        raise ValueError("numerical_hessian chỉ nhận x 1 chiều")
    n = base.shape[0]
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            def val(si: int, sj: int) -> float:
                p = base.copy(); p[i] += si * delta; p[j] += sj * delta
                return scalar_value(f(p))
            H[i, j] = (val(1, 1) - val(1, -1) - val(-1, 1) + val(-1, -1)) / (4.0 * delta * delta)
            H[j, i] = H[i, j]
    return H
