"""Đạo hàm số: gradient, Jacobian, Hessian (Chương 3, Bài 1 và Bài 3).

Quy ước lớp: grad f (f: R^n -> R^m) là ma trận n x m, cột j là gradient của f_j.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ._validation import finite_array, scalar_value


def _check_delta(delta: float) -> float:
    """Bước sai phân là số thực vô hướng dương; O(1).

    Parameters
    ----------
    delta : float, dương hữu hạn
        Bước nhiễu tọa độ.

    Returns
    -------
    float, bước sai phân

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1).
    """
    delta = scalar_value(delta, "delta")
    if delta <= 0:
        raise ValueError(f"delta phải là số dương hữu hạn, nhận {delta!r}")
    return delta


def _check_point(x: np.ndarray) -> np.ndarray:
    """Kiểm mảng thực không rỗng, ít nhất 1 chiều; trả bản sao, O(n).

    Parameters
    ----------
    x : array_like, shape bất kỳ; số thực hữu hạn, không rỗng
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, cùng shape, ít nhất 1 chiều

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(N).
    """
    arr = finite_array(x, "x")
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError("x phải là mảng không rỗng có ít nhất 1 chiều")
    return arr.copy()                                  # bản sao: không sửa x của người gọi


def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5,
                       method: str = "central") -> np.ndarray:
    """Gradient số của f: R^n -> R (x có thể là mảng bất kỳ shape, kết quả cùng shape).

central: df/dx_i ~ [f(x + d e_i) - f(x - d e_i)] / (2d)   sai số O(d^2)
forward: df/dx_i ~ [f(x + d e_i) - f(x)] / d               sai số O(d)

    Parameters
    ----------
    f : callable, nhận mảng x và trả scalar hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape bất kỳ; số thực hữu hạn, không rỗng
        Tham số theo công thức ở trên.
    delta : float, dương hữu hạn
        Bước nhiễu tọa độ.
    method : str, 'central' hoặc 'forward'
        Chọn công thức sai phân.

    Returns
    -------
    ndarray, cùng shape x

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    2n hoặc n+1 lần gọi f; O(n²) sao chép mảng.
    """
    if method not in ("central", "forward"):
        raise ValueError(f"method phải là 'central' hoặc 'forward', nhận {method!r}")
    delta = _check_delta(delta)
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

    Parameters
    ----------
    f : callable, nhận x(n,) và trả vector (m,) cố định
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    delta : float, dương hữu hạn
        Bước nhiễu tọa độ.

    Returns
    -------
    ndarray, shape (n,m), Jacobian chuyển vị

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    2n+1 lần gọi f; O(n²+nm) ngoài f.
    """
    delta = _check_delta(delta)
    base = _check_point(x)
    if base.ndim != 1:
        raise ValueError("numerical_jacobian chỉ nhận x 1 chiều")
    n = base.shape[0]
    expected = finite_array(f(base.copy()), "f(x)")
    if expected.ndim != 1:
        raise ValueError("f(x) phải là vector 1 chiều")
    expected_shape = expected.shape
    rows = []
    for i in range(n):
        plus = base.copy(); plus[i] += delta
        minus = base.copy(); minus[i] -= delta
        # Callback có thể tái sử dụng một buffer: lưu bản sao trước lần gọi kế tiếp.
        fp = finite_array(f(plus), "f(x+delta)").copy()
        fm = finite_array(f(minus), "f(x-delta)")
        if fp.shape != expected_shape or fm.shape != expected_shape:
            raise ValueError("shape đầu ra f phải cố định")
        d = (fp - fm) / (2.0 * delta)
        rows.append(d)
    return np.vstack(rows)


def numerical_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-4) -> np.ndarray:
    """Hessian số của f: R^n -> R bằng sai phân trung tâm bậc hai (đối xứng theo cách tính).

H_ij ~ [f(x+d ei+d ej) - f(x+d ei-d ej) - f(x-d ei+d ej) + f(x-d ei-d ej)] / (4 d^2)
Mặc định delta=1e-4 (lớn hơn gradient) vì chia cho d^2 làm sai số làm tròn nở ra ~ eps/d^2.
Độ phức tạp O(n^2) lần gọi f.

    Parameters
    ----------
    f : callable, nhận mảng x và trả scalar hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    delta : float, dương hữu hạn
        Bước nhiễu tọa độ.

    Returns
    -------
    ndarray, shape (n,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n²) lần gọi f; O(n³) sao chép mảng.
    """
    delta = _check_delta(delta)
    base = _check_point(x)
    if base.ndim != 1:
        raise ValueError("numerical_hessian chỉ nhận x 1 chiều")
    n = base.shape[0]
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            def val(si: int, sj: int) -> float:
                """Tính giá trị hàm tại điểm dịch chuyển dùng trong Hessian.

                Parameters
                ----------
                si : int, +1 hoặc -1
                    Tham số theo công thức ở trên.
                sj : int, +1 hoặc -1
                    Tham số theo công thức ở trên.

                Returns
                -------
                float, giá trị f tại x+si δ e_i+sj δ e_j

                Raises
                ------
                ValueError
                    Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

                Complexity
                ----------
                O(n) ngoài một lần gọi f.
                """
                p = base.copy(); p[i] += si * delta; p[j] += sj * delta
                return scalar_value(f(p))
            H[i, j] = (val(1, 1) - val(1, -1) - val(-1, 1) + val(-1, -1)) / (4.0 * delta * delta)
            H[j, i] = H[i, j]
    return H
