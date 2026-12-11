"""Bài 4: hàm mất mát hồi quy ridge L(w) = ||X w - y||^2 + lam * ||w||^2 (KHÔNG chia n)."""
from __future__ import annotations

import numpy as np

from ._validation import finite_array

from ._linalg import det_gauss, solve_gauss


def _check(X: np.ndarray, y: np.ndarray, lam: float, w: np.ndarray | None = None):
    X = finite_array(X, "X")
    y = finite_array(y, "y")
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X {X.shape} và y {y.shape} không khớp (cần X: m x n, y: m)")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam phải >= 0, nhận {lam!r}")
    if w is not None:
        w = finite_array(w, "w")
        if w.shape != (X.shape[1],):
            raise ValueError(f"w phải có shape ({X.shape[1]},), nhận {w.shape}")
    return X, y, w


def ridge_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """L(w) = ||Xw - y||^2 + lam ||w||^2.
    Độ phức tạp: O(mn).
    """
    X, y, w = _check(X, y, lam, w)
    r = X @ w - y
    return float(r @ r + lam * (w @ w))


def ridge_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """grad L = 2 X^T (Xw - y) + 2 lam w.
    Độ phức tạp: O(mn).
    """
    X, y, w = _check(X, y, lam, w)
    return 2.0 * X.T @ (X @ w - y) + 2.0 * lam * w


def ridge_hessian(X: np.ndarray, lam: float) -> np.ndarray:
    """Hessian = 2 X^T X + 2 lam I (không phụ thuộc w).
    Độ phức tạp: O(mn²).
    """
    X = finite_array(X, "X")
    if X.ndim != 2:
        raise ValueError(f"X phải là ma trận 2 chiều, nhận ndim={X.ndim}")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam phải >= 0, nhận {lam!r}")
    return 2.0 * X.T @ X + 2.0 * lam * np.eye(X.shape[1])


def is_positive_definite(H: np.ndarray, tol: float = 1e-10) -> bool:
    """Tiêu chuẩn Sylvester: đối xứng và mọi định thức con chính trên-trái đều > 0.
    Độ phức tạp: O(n⁴), dùng định thức con đã chuẩn hóa; gần suy biến có thể bị từ chối.
    """
    H = finite_array(H, "H")
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"cần ma trận vuông, nhận {H.shape}")
    if not np.isfinite(tol) or tol < 0:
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
    Độ phức tạp: O(mn²+n³).
    """
    X, y, _ = _check(X, y, lam)
    return solve_gauss(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
