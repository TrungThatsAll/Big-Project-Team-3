"""Bài 5: khai triển Taylor bậc 1, bậc 2 của hàm nhiều biến + đo bậc hội tụ."""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array, scalar_value


def _center(x0: np.ndarray) -> np.ndarray:
    """Kiểm tâm khai triển shape (n,), trả bản sao; O(n).

    Parameters
    ----------
    x0 : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,), bản sao

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n).
    """
    c = finite_array(x0, "x0")
    if c.ndim != 1:
        raise ValueError("tâm khai triển x0 phải là vector 1 chiều")
    return c.copy()


def taylor1(f: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray],
            x0: np.ndarray) -> Callable[[np.ndarray], float]:
    """T1(x) = f(x0) + grad f(x0)^T (x - x0).  Sai số o(||h||) ~ O(r^2).

    Parameters
    ----------
    f : callable, nhận mảng x và trả scalar hữu hạn
        Tham số theo công thức ở trên.
    grad : callable, nhận x và trả gradient cùng shape x
        Tham số theo công thức ở trên.
    x0 : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    callable, nhận x(n,), trả float T1(x)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n) mỗi lần đánh giá, chưa kể dựng tâm.
    """
    c = _center(x0)
    f0, g0 = scalar_value(f(c.copy())), finite_array(grad(c.copy()), "gradient").copy()

    if g0.shape != c.shape:
        raise ValueError("gradient phải cùng shape x0")

    def t1(x: np.ndarray) -> float:
        """Tính giá trị hàm tại điểm dịch chuyển dùng trong Hessian.

        Parameters
        ----------
        x : array_like, shape (n,), số thực hữu hạn
            Tham số theo công thức ở trên.

        Returns
        -------
        float, f0 + g0.T @ (x-c)

        Raises
        ------
        ValueError
            Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

        Complexity
        ----------
        O(n).
        """
        point = finite_array(x, "x")
        if point.shape != c.shape:
            raise ValueError(f"x phải có shape {c.shape}, nhận {point.shape}")
        h = point - c
        return float(f0 + g0 @ h)
    return t1


def taylor2(f: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray],
            hess: Callable[[np.ndarray], np.ndarray], x0: np.ndarray) -> Callable[[np.ndarray], float]:
    """T2(x) = f(x0) + grad^T h + (1/2) h^T H h, h = x - x0.  Sai số ~ O(r^3).

    Parameters
    ----------
    f : callable, nhận mảng x và trả scalar hữu hạn
        Tham số theo công thức ở trên.
    grad : callable, nhận x và trả gradient cùng shape x
        Tham số theo công thức ở trên.
    hess : callable, nhận x(n,) và trả Hessian (n,n)
        Tham số theo công thức ở trên.
    x0 : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    callable, nhận x(n,), trả float T2(x)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n²) mỗi lần đánh giá, chưa kể dựng tâm.
    """
    c = _center(x0)
    f0 = scalar_value(f(c.copy()))
    g0 = finite_array(grad(c.copy()), "gradient").copy()
    H0 = finite_array(hess(c.copy()), "Hessian").copy()

    if g0.shape != c.shape or H0.shape != (c.size, c.size):
        raise ValueError("shape gradient hoặc Hessian không hợp lệ")

    def t2(x: np.ndarray) -> float:
        """Tính giá trị hàm tại điểm dịch chuyển dùng trong Hessian.

        Parameters
        ----------
        x : array_like, shape (n,), số thực hữu hạn
            Tham số theo công thức ở trên.

        Returns
        -------
        float, f0 + g0.T @ h + h.T @ H0 @ h / 2

        Raises
        ------
        ValueError
            Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

        Complexity
        ----------
        O(n²).
        """
        point = finite_array(x, "x")
        if point.shape != c.shape:
            raise ValueError(f"x phải có shape {c.shape}, nhận {point.shape}")
        h = point - c
        return float(f0 + g0 @ h + 0.5 * h @ H0 @ h)
    return t2


def convergence_order(radii: np.ndarray, errors: np.ndarray) -> float:
    """Độ dốc của đường thẳng log10(sai số) theo log10(bán kính) (bình phương tối thiểu).

    Parameters
    ----------
    radii : array_like, shape (k,), số thực hữu hạn
        Tham số theo công thức ở trên.
    errors : array_like, shape (k,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    float, hệ số góc log-log

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.
        Bán kính/sai số không dương hoặc bán kính không phân biệt được.

    Complexity
    ----------
    O(k).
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
