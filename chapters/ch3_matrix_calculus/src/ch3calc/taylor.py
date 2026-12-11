"""Bài 5: khai triển Taylor bậc 1, bậc 2 của hàm nhiều biến + đo bậc hội tụ."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array, scalar_value


def _center(x0: np.ndarray) -> np.ndarray:
    c = finite_array(x0, "x0")
    if c.ndim != 1:
        raise ValueError("tâm khai triển x0 phải là vector 1 chiều")
    return c.copy()


def taylor1(f: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray],
            x0: np.ndarray) -> Callable[[np.ndarray], float]:
    """T1(x) = f(x0) + grad f(x0)^T (x - x0).  Sai số o(||h||) ~ O(r^2).
    Độ phức tạp: Mỗi lần đánh giá O(n), không kể chi phí dựng tại tâm.
    """
    c = _center(x0)
    f0, g0 = scalar_value(f(c.copy())), finite_array(grad(c.copy()), "gradient").copy()

    if g0.shape != c.shape:
        raise ValueError("gradient phải cùng shape x0")

    def t1(x: np.ndarray) -> float:
        point = finite_array(x, "x")
        if point.shape != c.shape:
            raise ValueError(f"x phải có shape {c.shape}, nhận {point.shape}")
        h = point - c
        return float(f0 + g0 @ h)
    return t1


def taylor2(f: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray],
            hess: Callable[[np.ndarray], np.ndarray], x0: np.ndarray) -> Callable[[np.ndarray], float]:
    """T2(x) = f(x0) + grad^T h + (1/2) h^T H h, h = x - x0.  Sai số ~ O(r^3).
    Độ phức tạp: Mỗi lần đánh giá O(n²), không kể chi phí dựng tại tâm.
    """
    c = _center(x0)
    f0 = scalar_value(f(c.copy()))
    g0 = finite_array(grad(c.copy()), "gradient").copy()
    H0 = finite_array(hess(c.copy()), "Hessian").copy()

    if g0.shape != c.shape or H0.shape != (c.size, c.size):
        raise ValueError("shape gradient hoặc Hessian không hợp lệ")

    def t2(x: np.ndarray) -> float:
        point = finite_array(x, "x")
        if point.shape != c.shape:
            raise ValueError(f"x phải có shape {c.shape}, nhận {point.shape}")
        h = point - c
        return float(f0 + g0 @ h + 0.5 * h @ H0 @ h)
    return t2


def convergence_order(radii: np.ndarray, errors: np.ndarray) -> float:
    """Độ dốc của đường thẳng log10(sai số) theo log10(bán kính) (bình phương tối thiểu).
    Độ phức tạp: O(k) cho k cặp dữ liệu.
    """
    r, e = finite_array(radii, "radii"), finite_array(errors, "errors")
    if r.shape != e.shape or r.ndim != 1 or r.size < 2:
        raise ValueError("cần ≥ 2 điểm, radii và errors cùng shape 1 chiều")
    if np.any(r <= 0) or np.any(e <= 0):
        raise ValueError("bán kính và sai số phải > 0 để lấy log")
    u, v = np.log10(r), np.log10(e)
    du = u - np.sum(u) / u.size
    dv = v - np.sum(v) / v.size
    denom = float(du @ du)
    if denom == 0.0:
        raise ValueError("cần ít nhất hai bán kính khác nhau")
    return float((du @ dv) / denom)
