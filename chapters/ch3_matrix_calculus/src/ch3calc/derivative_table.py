"""Bài 3: bảng đạo hàm giải tích (quy ước lớp: grad f(X) cùng shape với X; grad(Ax) = A^T).

Mỗi hàm kiểm tra shape, không sửa đầu vào, trả mảng mới.
"""
from __future__ import annotations

import numpy as np

from ._validation import finite_array

from ._linalg import det_gauss


def _vec(v: np.ndarray, name: str) -> np.ndarray:
    """Kiểm vector thực hữu hạn shape (n,), O(n).

    Parameters
    ----------
    v : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    name : str, tên dùng trong thông báo lỗi
        Nhãn đầu vào trong thông báo lỗi.

    Returns
    -------
    ndarray, shape (n,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n).
    """
    a = finite_array(v, name)
    if a.ndim != 1:
        raise ValueError(f"{name} phải là vector 1 chiều, nhận ndim={a.ndim}")
    return a


def _mat(M: np.ndarray, name: str) -> np.ndarray:
    """Kiểm ma trận thực hữu hạn shape (m,n), O(mn).

    Parameters
    ----------
    M : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    name : str, tên dùng trong thông báo lỗi
        Nhãn đầu vào trong thông báo lỗi.

    Returns
    -------
    ndarray, shape (m,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    a = finite_array(M, name)
    if a.ndim != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều, nhận ndim={a.ndim}")
    return a


def grad_a_dot_x(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """f(x) = a^T x  =>  grad = a.

    Parameters
    ----------
    a : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n).
    """
    a, x = _vec(a, "a"), _vec(x, "x")
    if a.shape != x.shape:
        raise ValueError(f"a {a.shape} và x {x.shape} phải cùng shape")
    return a.copy()


def grad_Ax(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """f(x) = A x (R^n -> R^m)  =>  grad = A^T  (shape n x m, theo quy ước lớp).

    Parameters
    ----------
    A : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,m)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    A, x = _mat(A, "A"), _vec(x, "x")
    if A.shape[1] != x.shape[0]:
        raise ValueError(f"A {A.shape} không nhân được với x {x.shape}")
    return A.T.copy()


def grad_quadratic_form(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """f(x) = x^T A x  =>  grad = (A + A^T) x   (A KHÔNG cần đối xứng).

    Parameters
    ----------
    A : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n²).
    """
    A, x = _mat(A, "A"), _vec(x, "x")
    if A.shape != (x.shape[0], x.shape[0]):
        raise ValueError(f"A phải vuông {x.shape[0]}x{x.shape[0]}, nhận {A.shape}")
    return (A + A.T) @ x


def grad_sq_residual(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """f(x) = ||A x - b||_2^2  =>  grad = 2 A^T (A x - b).

    Parameters
    ----------
    A : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    x : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    b : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.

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
    A, x, b = _mat(A, "A"), _vec(x, "x"), _vec(b, "b")
    if A.shape[1] != x.shape[0] or A.shape[0] != b.shape[0]:
        raise ValueError(f"shape không khớp: A {A.shape}, x {x.shape}, b {b.shape}")
    return 2.0 * A.T @ (A @ x - b)


def grad_trace_AX(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """f(X) = trace(A X)  =>  grad_X = A^T.  (A: p x m, X: m x p, A X vuông).

    Parameters
    ----------
    A : array_like, shape (p,m), số thực hữu hạn
        Tham số theo công thức ở trên.
    X : array_like, shape (m,p), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (m,p)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mp).
    """
    A, X = _mat(A, "A"), _mat(X, "X")
    if A.shape != X.shape[::-1]:
        raise ValueError(f"cần A {A.shape} = chuyển vị shape của X {X.shape}")
    return A.T.copy()


def grad_trace_XtAX(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """f(X) = trace(X^T A X)  =>  grad_X = (A + A^T) X.  (A: m x m, X: m x n).

    Parameters
    ----------
    A : array_like, shape (m,m), số thực hữu hạn
        Tham số theo công thức ở trên.
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (m,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(m²n).
    """
    A, X = _mat(A, "A"), _mat(X, "X")
    if A.shape != (X.shape[0], X.shape[0]):
        raise ValueError(f"A phải vuông {X.shape[0]}x{X.shape[0]}, nhận {A.shape}")
    return (A + A.T) @ X


def grad_aXb(a: np.ndarray, X: np.ndarray, b: np.ndarray) -> np.ndarray:
    """f(X) = a^T X b  =>  grad_X = a b^T.  (a: m, X: m x n, b: n).

    Parameters
    ----------
    a : array_like, shape (m,), số thực hữu hạn
        Tham số theo công thức ở trên.
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.
    b : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (m,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    a, X, b = _vec(a, "a"), _mat(X, "X"), _vec(b, "b")
    if X.shape != (a.shape[0], b.shape[0]):
        raise ValueError(f"X {X.shape} không khớp a {a.shape}, b {b.shape}")
    return np.outer(a, b)


def grad_frobenius_sq(X: np.ndarray) -> np.ndarray:
    """f(X) = ||X||_F^2  =>  grad_X = 2 X.

    Parameters
    ----------
    X : array_like, shape (m,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (m,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(mn).
    """
    return 2.0 * _mat(X, "X")


def cofactor_matrix(X: np.ndarray) -> np.ndarray:
    """Ma trận phần phụ đại số C, C_ij = (-1)^{i+j} * det(M_ij) (M_ij: bỏ hàng i, cột j). O(n^5).

    Parameters
    ----------
    X : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n⁵).
    """
    X = _mat(X, "X")
    n = X.shape[0]
    if X.shape[1] != n or n == 0:
        raise ValueError(f"cần ma trận vuông, nhận {X.shape}")
    if n == 1:
        return np.array([[1.0]])
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(X, i, axis=0), j, axis=1)
            C[i, j] = (-1.0) ** (i + j) * det_gauss(minor)
    return C


def grad_det(X: np.ndarray) -> np.ndarray:
    """f(X) = det X  =>  grad_X = ma trận phần phụ đại số = det(X) X^{-T} (khi X khả nghịch).

Dùng phần phụ đại số nên vẫn xác định cả khi X suy biến (không cần X^{-1}).

    Parameters
    ----------
    X : array_like, shape (n,n), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (n,n)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(n⁵).
    """
    return cofactor_matrix(X)
