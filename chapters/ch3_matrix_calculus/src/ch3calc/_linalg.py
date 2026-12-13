"""Bộ đại số tuyến tính nhỏ TỰ CÀI (không dùng np.linalg) – dùng cho det, cofactor, ridge.

Sau này Chương 1 (Gauss–Jordan, định thức) sẽ thay thế; giữ giao diện để thay dễ.
"""
from __future__ import annotations

import numpy as np

from ._validation import finite_array

_TOL = 1e-12


def _as_square(A: np.ndarray) -> np.ndarray:
    """Kiểm ma trận thực vuông (n,n), trả bản sao; O(n²).

    Parameters
    ----------
    A : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,n), bản sao

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n²).
    """
    A = finite_array(A, "A")
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"cần ma trận vuông không rỗng, nhận shape {A.shape}")
    return A.copy()                                   # không sửa dữ liệu gốc


def det_gauss(A: np.ndarray) -> float:
    """Định thức bằng khử Gauss có chọn pivot một phần (partial pivoting).

det(A) = (-1)^{số lần đổi hàng} * tích các phần tử pivot.  Độ phức tạp O(n^3).
Trả 0.0 khi pivot bằng 0; không áp dụng ngưỡng của bài toán giải hệ cho định thức.

    Parameters
    ----------
    A : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    float, định thức (0 nếu pivot đúng 0)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n³).
    """
    M = _as_square(A)
    n = M.shape[0]
    sign, det = 1.0, 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))      # hàng có |pivot| lớn nhất
        if M[p, k] == 0.0:
            return 0.0
        if p != k:
            M[[k, p]] = M[[p, k]]
            sign = -sign                              # đổi hai hàng đổi dấu định thức
        det *= M[k, k]
        M[k + 1:, k:] -= np.outer(M[k + 1:, k] / M[k, k], M[k, k:])
    return float(sign * det)


def solve_gauss(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Giải Ax = b bằng khử Gauss + thế ngược, có pivot một phần. O(n^3).

Ném ValueError nếu A suy biến hoặc sai kích thước.

    Parameters
    ----------
    A : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    b : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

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
    O(n³).
    """
    M = _as_square(A)
    n = M.shape[0]
    v = finite_array(b, "b").copy()
    if v.shape != (n,):
        raise ValueError(f"b phải có shape ({n},), nhận {v.shape}")
    scale = float(np.max(np.abs(M)))
    for k in range(n):
        p = k + int(np.argmax(np.abs(M[k:, k])))
        if abs(M[p, k]) <= _TOL * scale:
            raise ValueError("ma trận suy biến, không giải được")
        if p != k:
            M[[k, p]] = M[[p, k]]
            v[[k, p]] = v[[p, k]]
        for i in range(k + 1, n):
            m = M[i, k] / M[k, k]
            M[i, k:] -= m * M[k, k:]
            v[i] -= m * v[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):                    # thế ngược
        x[i] = (v[i] - float(np.dot(M[i, i + 1:], x[i + 1:]))) / M[i, i]
    return x
