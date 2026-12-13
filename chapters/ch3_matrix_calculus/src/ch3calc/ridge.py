"""Bài 4: hàm mất mát hồi quy ridge L(w) = ||X w - y||^2 + lam * ||w||^2 (KHÔNG chia n)."""
from __future__ import annotations

import numpy as np

from ._validation import finite_array, scalar_value

from ._linalg import det_gauss, solve_gauss


def _check(X: np.ndarray, y: np.ndarray, lam: float, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Kiểm tra shape và chuẩn hóa lambda; O(mn). w=None chỉ dùng khi giải hệ.

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    y : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.
    lam : float, không âm hữu hạn
        Hệ số phạt ridge.
    w : array_like, shape (n,), hoặc None khi giải hệ
        Tham số theo công thức ở trên.

    Returns
    -------
    tuple (X, y, w hoặc None, lam), shape như đầu vào

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    X = finite_array(X, "X")
    y = finite_array(y, "y")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X {X.shape} và y {y.shape} không khớp (cần X: m x n, y: m)")
    lam = scalar_value(lam, "lam")
    if lam < 0:
        raise ValueError(f"lam phải >= 0, nhận {lam!r}")
    if w is not None:
        w = finite_array(w, "w")
        if w.shape != (X.shape[1],):
            raise ValueError(f"w phải có shape ({X.shape[1]},), nhận {w.shape}")
    return X, y, w, lam


def ridge_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """L(w) = ||Xw - y||^2 + lam ||w||^2. X (m,n), y (m,), w (n,) → scalar.

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    y : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.
    w : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    lam : float, không âm hữu hạn
        Hệ số phạt ridge.

    Returns
    -------
    float, L(w)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    if w is None:
        raise ValueError("w phải là vector")
    X, y, w, lam = _check(X, y, lam, w)
    r = X @ w - y
    return float(r @ r + lam * (w @ w))


def ridge_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """grad L = 2 X^T (Xw - y) + 2 lam w. X (m,n), y (m,), w (n,) → (n,).

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    y : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.
    w : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    lam : float, không âm hữu hạn
        Hệ số phạt ridge.

    Returns
    -------
    ndarray, shape (n,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    if w is None:
        raise ValueError("w phải là vector")
    X, y, w, lam = _check(X, y, lam, w)
    return 2.0 * X.T @ (X @ w - y) + 2.0 * lam * w


def ridge_hessian(X: np.ndarray, lam: float) -> np.ndarray:
    """Hessian = 2 X^T X + 2 lam I (không phụ thuộc w). X (m,n) → (n,n).

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    lam : float, không âm hữu hạn
        Hệ số phạt ridge.

    Returns
    -------
    ndarray, shape (n,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn²).
    """
    X = finite_array(X, "X")
    if X.ndim != 2:
        raise ValueError(f"X phải là ma trận 2 chiều, nhận ndim={X.ndim}")
    lam = scalar_value(lam, "lam")
    if lam < 0:
        raise ValueError(f"lam phải >= 0, nhận {lam!r}")
    return 2.0 * X.T @ X + 2.0 * lam * np.eye(X.shape[1])


def is_positive_definite(H: np.ndarray, tol: float = 1e-10) -> bool:
    """Tiêu chuẩn Sylvester: đối xứng và mọi định thức con chính trên-trái đều > 0.

    Parameters
    ----------
    H : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    tol : float, không âm hữu hạn
        Ngưỡng kiểm tra số học.

    Returns
    -------
    bool, xác định dương theo ngưỡng số học

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n⁴).
    """
    H = finite_array(H, "H")
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"cần ma trận vuông, nhận {H.shape}")
    tol = scalar_value(tol, "tol")
    if tol < 0:
        raise ValueError("tol phải hữu hạn và không âm")
    scale = float(np.max(np.abs(H)))
    if scale == 0.0:
        return False
    # Chuẩn hóa để ngưỡng không phụ thuộc đơn vị đo của H.
    H = H / scale
    if not np.allclose(H, H.T, atol=1e-9, rtol=0):
        return False
    return all(det_gauss(H[:k, :k]) > tol for k in range(1, H.shape[0] + 1))


def ridge_solve(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Nghiệm w* thỏa grad L = 0:  (X^T X + lam I) w = X^T y (giải bằng khử Gauss tự cài).

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    y : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.
    lam : float, không âm hữu hạn
        Hệ số phạt ridge.

    Returns
    -------
    ndarray, shape (n,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.
        Hệ suy biến hoặc gần suy biến theo dung sai pivot.

    Complexity
    ----------
    O(mn²+n³).
    """
    X, y, _, lam = _check(X, y, lam)
    return solve_gauss(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
