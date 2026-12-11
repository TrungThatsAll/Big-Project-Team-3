"""Cài đặt thuật toán ma trận Chương 1, không dùng hàm đại số tuyến tính có sẵn."""
from __future__ import annotations
from numpy.typing import ArrayLike
import numpy as np


def _matrix(A: ArrayLike, *, complex_ok: bool = False) -> np.ndarray:
    """Kiểm tra ma trận 2D và tạo bản sao float64; O(mn).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận số hữu hạn.
    complex_ok : bool
        Cho phép kiểu complex128 nếu True.

    Returns
    -------
    ndarray, shape (m, n)
        Bản sao float64 hoặc complex128.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    arr = np.asarray(A)
    if arr.ndim != 2:
        raise ValueError('Đầu vào phải là ma trận hai chiều.')
    if np.iscomplexobj(arr) and (not complex_ok):
        raise ValueError('Hàm này chỉ hỗ trợ ma trận thực.')
    dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
    arr = np.array(arr, dtype=dtype, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError('Ma trận phải chứa các số hữu hạn.')
    return arr


def transpose(A: ArrayLike) -> np.ndarray:
    """Chuyển vị: B[j,i]=A[i,j]. Input (m,n), output (n,m); O(mn).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.

    Returns
    -------
    ndarray, shape (n, m)
        Ma trận chuyển vị.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    a = _matrix(A)
    m, n = a.shape
    out = np.zeros((n, m), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            out[j, i] = a[i, j]
    return out


def conjugate_transpose(A: ArrayLike) -> np.ndarray:
    """Chuyển vị liên hợp B[j,i]=conj(A[i,j]); O(mn).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực hoặc phức.

    Returns
    -------
    ndarray, shape (n, m)
        Chuyển vị liên hợp.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    a = _matrix(A, complex_ok=True)
    m, n = a.shape
    out = np.zeros((n, m), dtype=np.result_type(a.dtype, np.complex128))
    for i in range(m):
        for j in range(n):
            out[j, i] = np.conjugate(a[i, j])
    return out


def add(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Cộng hai ma trận cùng shape; C[i,j]=A[i,j]+B[i,j], O(mn).

    Parameters
    ----------
    A, B : array_like, shape (m, n)
        Hai ma trận thực cùng kích thước.

    Returns
    -------
    ndarray, shape (m, n)
        Tổng.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    a, b = (_matrix(A), _matrix(B))
    if a.shape != b.shape:
        raise ValueError('Hai ma trận phải cùng kích thước.')
    m, n = a.shape
    out = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            out[i, j] = a[i, j] + b[i, j]
    return out


def multiply(A: ArrayLike, B: ArrayLike) -> np.ndarray:
    """Nhân C[i,j]=sum_k A[i,k]B[k,j]; A(m,n), B(n,p), O(mnp).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Thừa số trái.
    B : array_like, shape (n, p)
        Thừa số phải.

    Returns
    -------
    ndarray, shape (m, p)
        Tích.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mnp).
    """
    a, b = (_matrix(A), _matrix(B))
    m, n = a.shape
    n2, p = b.shape
    if n != n2:
        raise ValueError('Số cột A phải bằng số hàng B.')
    out = np.zeros((m, p), dtype=np.float64)
    for i in range(m):
        for j in range(p):
            total = 0.0
            for k in range(n):
                total += a[i, k] * b[k, j]
            out[i, j] = total
    return out


def matrix_power(A: ArrayLike, k: int) -> np.ndarray:
    """Tính A^k (A vuông, k nguyên không âm) bằng bình phương nhanh; O(n³log k).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực vuông.
    k : int
        Số mũ nguyên không âm.

    Returns
    -------
    ndarray, shape (n, n)
        Lũy thừa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(n^3 log(k+1) + n^2).
    """
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Lũy thừa chỉ áp dụng cho ma trận vuông.')
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError('Số mũ phải là số nguyên không âm.')
    n = a.shape[0]
    result = np.eye(n)
    base = a.copy()
    exp = k
    while exp > 0:
        if exp % 2 == 1:
            result = multiply(result, base)
        exp //= 2
        if exp:
            base = multiply(base, base)
    return result


def is_square(A: ArrayLike) -> bool:
    """Kiểm tra ma trận vuông; O(1) sau khi kiểm tra shape.

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.

    Returns
    -------
    bool
        True nếu m = n.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn) kể cả kiểm tra và sao chép.
    """
    a = _matrix(A)
    return a.shape[0] == a.shape[1]


def is_upper_triangular(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Ma trận vuông tam giác trên nếu mọi phần tử dưới đường chéo ≤ tol; O(n²).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        return False
    for i in range(1, a.shape[0]):
        for j in range(i):
            if abs(a[i, j]) > tol:
                return False
    return True


def is_lower_triangular(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Ma trận vuông tam giác dưới nếu mọi phần tử trên đường chéo ≤ tol; O(n²).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        return False
    for i in range(a.shape[0]):
        for j in range(i + 1, a.shape[1]):
            if abs(a[i, j]) > tol:
                return False
    return True


def is_diagonal(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận chéo; O(n²).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)


def is_symmetric(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Kiểm tra A=Aᵀ với ma trận thực vuông; O(n²).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        return False
    n = a.shape[0]
    for i in range(n):
        for j in range(n):
            if abs(a[i, j] - a[j, i]) > tol:
                return False
    return True


def is_hermitian(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Kiểm tra A=Aᴴ; hỗ trợ số phức; O(n²).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực hoặc phức.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A, complex_ok=True)
    if a.shape[0] != a.shape[1]:
        return False
    n = a.shape[0]
    for i in range(n):
        for j in range(n):
            if abs(a[i, j] - np.conjugate(a[j, i])) > tol:
                return False
    return True


def is_row_echelon(A: ArrayLike, tol: float = 1e-10) -> bool:
    """Kiểm tra pivot dịch sang phải, dưới pivot bằng 0, hàng 0 ở cuối; O(mn).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực.
    tol : float
        Dung sai tuyệt đối cho phép kiểm tra dạng.

    Returns
    -------
    bool
        True nếu thỏa định nghĩa.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    m, n = a.shape
    prev = -1
    zero_seen = False
    for i in range(m):
        nz = [j for j in range(n) if abs(a[i, j]) > tol]
        if not nz:
            zero_seen = True
            continue
        if zero_seen or nz[0] <= prev:
            return False
        prev = nz[0]
        for r in range(i + 1, m):
            if abs(a[r, prev]) > tol:
                return False
    return True


def determinant_laplace(A: ArrayLike) -> float:
    """Định thức bằng khai triển Laplace hàng đầu; O(n!).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực vuông.

    Returns
    -------
    float
        Định thức; det ma trận 0x0 quy ước bằng 1.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(n!).
    """
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Định thức yêu cầu ma trận vuông.')
    n = a.shape[0]
    if n == 0:
        return 1.0
    if n == 1:
        return float(a[0, 0])
    if n == 2:
        return float(a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0])
    total = 0.0
    for j in range(n):
        minor = np.delete(np.delete(a, 0, axis=0), j, axis=1)
        total += (-1.0) ** j * a[0, j] * determinant_laplace(minor)
    return float(total)


def determinant_gauss(A: ArrayLike, tol: float = 1e-12) -> float:
    """Định thức bằng tích pivot khử Gauss; mỗi lần đổi hàng đổi dấu; O(n³).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực hữu hạn.
    tol : float
        Ngưỡng pivot tương đối với max(abs(A)).

    Returns
    -------
    float
        Định thức xấp xỉ.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(n^3).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Định thức yêu cầu ma trận vuông.')
    n = a.shape[0]
    if n == 0:
        return 1.0
    scale = float(np.max(np.abs(a)))
    if abs(scale) <= 0.0:
        return 0.0
    a /= scale
    det = np.longdouble(1.0)
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(a[r, col]))
        if abs(a[pivot_row, col]) <= tol:
            return 0.0
        if pivot_row != col:
            a[[col, pivot_row], :] = a[[pivot_row, col], :]
            det *= -1.0
        pivot = a[col, col]
        det *= pivot
        for r in range(col + 1, n):
            factor = a[r, col] / pivot
            for c in range(col + 1, n):
                a[r, c] -= factor * a[col, c]
            a[r, col] = 0.0
    return float(det * np.longdouble(scale) ** n)


def rank_gauss(A: ArrayLike, tol: float = 1e-10) -> int:
    """Tính hạng bằng khử Gauss có partial pivoting; O(mn·min(m,n)).

    Parameters
    ----------
    A : array_like, shape (m, n)
        Ma trận thực hữu hạn.
    tol : float
        Ngưỡng pivot tương đối với max(abs(A)).

    Returns
    -------
    int
        Hạng số học theo dung sai.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(mn min(m,n)).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    m, n = a.shape
    pivot_row = 0
    rank = 0
    if not a.size:
        return 0
    scale = float(np.max(np.abs(a)))
    if abs(scale) <= 0.0:
        return 0
    a /= scale
    for col in range(n):
        if pivot_row >= m:
            break
        best = max(range(pivot_row, m), key=lambda r: abs(a[r, col]))
        if abs(a[best, col]) <= tol:
            continue
        if best != pivot_row:
            a[[pivot_row, best], :] = a[[best, pivot_row], :]
        pivot = a[pivot_row, col]
        for r in range(pivot_row + 1, m):
            factor = a[r, col] / pivot
            for c in range(col, n):
                a[r, c] -= factor * a[pivot_row, c]
            a[r, col] = 0.0
        rank += 1
        pivot_row += 1
    return rank


def inverse_gauss_jordan(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """Tìm A⁻¹ từ [A|I] bằng Gauss–Jordan có pivot; O(n³).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực hữu hạn.
    tol : float
        Ngưỡng pivot tương đối với max(abs(A)).

    Returns
    -------
    ndarray, shape (n, n)
        Nghịch đảo.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn. Ma trận suy biến theo dung sai.

    Complexity
    ----------
    O(n^3).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Ma trận nghịch đảo phải vuông.')
    n = a.shape[0]
    if n == 0:
        return a
    scale = float(np.max(np.abs(a)))
    if abs(scale) <= 0.0:
        raise ValueError('Ma trận suy biến, không có nghịch đảo.')
    aug = np.concatenate((a / scale, np.eye(n)), axis=1)
    for col in range(n):
        best = max(range(col, n), key=lambda r: abs(aug[r, col]))
        if abs(aug[best, col]) <= tol:
            raise ValueError('Ma trận suy biến, không có nghịch đảo.')
        if best != col:
            aug[[col, best], :] = aug[[best, col], :]
        aug[col, :] /= aug[col, col]
        for r in range(n):
            if r != col:
                factor = aug[r, col]
                aug[r, :] -= factor * aug[col, :]
    return aug[:, n:] / scale


def cofactor_matrix(A: ArrayLike) -> np.ndarray:
    """Tính ma trận phần bù đại số C[i,j]=(-1)^(i+j)det(Mij); O(n²(n−1)!).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực vuông.

    Returns
    -------
    ndarray, shape (n, n)
        Ma trận phần bù đại số.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.

    Complexity
    ----------
    O(n^2 (n-1)!).
    """
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Ma trận phụ hợp phải vuông.')
    n = a.shape[0]
    cof = np.zeros((n, n), dtype=np.float64)
    if n == 1:
        cof[0, 0] = 1.0
        return cof
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(a, i, axis=0), j, axis=1)
            cof[i, j] = (-1.0) ** (i + j) * determinant_laplace(minor)
    return cof


def inverse_adjugate(A: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """Tính A⁻¹=adj(A)/det(A)=Cᵀ/det(A); O(n²(n−1)! + n³).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận thực hữu hạn.
    tol : float
        Ngưỡng pivot tương đối với max(abs(A)).

    Returns
    -------
    ndarray, shape (n, n)
        Nghịch đảo.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn. Ma trận suy biến theo dung sai.

    Complexity
    ----------
    O(n^2 (n-1)! + n^3).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    if a.shape[0] != a.shape[1]:
        raise ValueError('Ma trận phải vuông.')
    n = a.shape[0]
    if n == 0:
        return a
    scale = float(np.max(np.abs(a)))
    if abs(scale) <= 0.0:
        raise ValueError('Ma trận suy biến, không có nghịch đảo.')
    b = a / scale
    if rank_gauss(b, tol) != n:
        raise ValueError('Ma trận suy biến theo dung sai.')
    det = determinant_laplace(b)
    if abs(det) <= 0.0:
        raise ValueError('Định thức bằng 0 trong số học dấu phẩy động.')
    return transpose(cofactor_matrix(b)) / det / scale


def solve_linear_system(A: ArrayLike, b: ArrayLike, tol: float = 1e-12) -> np.ndarray:
    """Giải Ax=b bằng Gauss–Jordan có pivot; A(n,n), b(n,) hoặc (n,1); O(n³).

    Parameters
    ----------
    A : array_like, shape (n, n)
        Ma trận hệ số thực.
    b : array_like, shape (n,) hoặc (n, 1)
        Vế phải.
    tol : float
        Ngưỡng pivot tương đối với max(abs(A)).

    Returns
    -------
    ndarray
        Nghiệm cùng shape với b.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn. Ma trận suy biến theo dung sai.

    Complexity
    ----------
    O(n^3).
    """
    if not np.isfinite(tol) or tol < 0:
        raise ValueError('tol phải hữu hạn và không âm.')
    a = _matrix(A)
    rhs = np.asarray(b)
    if np.iscomplexobj(rhs):
        raise ValueError('b phải là vector thực.')
    rhs = np.array(rhs, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(rhs)):
        raise ValueError('b phải hữu hạn.')
    if a.shape[0] != a.shape[1]:
        raise ValueError('A phải là ma trận vuông.')
    if rhs.ndim == 1:
        rhs = rhs.reshape((-1, 1))
        was_vector = True
    elif rhs.ndim == 2 and rhs.shape[1] == 1:
        was_vector = False
    else:
        raise ValueError('b phải có shape (n,) hoặc (n,1).')
    n = a.shape[0]
    if rhs.shape[0] != n:
        raise ValueError('Kích thước A và b không tương thích.')
    if n == 0:
        return rhs[:, 0] if was_vector else rhs
    scale = float(np.max(np.abs(a)))
    if abs(scale) <= 0.0:
        raise ValueError('Hệ không có nghiệm duy nhất.')
    aug = np.concatenate((a / scale, rhs / scale), axis=1)
    for col in range(n):
        best = max(range(col, n), key=lambda r: abs(aug[r, col]))
        if abs(aug[best, col]) <= tol:
            raise ValueError('Hệ không có nghiệm duy nhất.')
        if best != col:
            aug[[col, best], :] = aug[[best, col], :]
        aug[col, :] /= aug[col, col]
        for r in range(n):
            if r != col:
                factor = aug[r, col]
                aug[r, :] -= factor * aug[col, :]
    result = aug[:, n:]
    return result[:, 0] if was_vector else result


def linear_regression_normal_equation(
    x: ArrayLike, y: ArrayLike
) -> tuple[np.ndarray, np.ndarray, float]:
    """Hồi quy y=w0+w1x qua (XᵀX)w=Xᵀy; trả w, y_hat, MSE; O(n).

    Parameters
    ----------
    x, y : array_like, shape (n,)
        Dữ liệu thực, n >= 2, x không hằng.

    Returns
    -------
    tuple of ndarray, ndarray, float
        w (2,), dự đoán (n,), MSE.

    Raises
    ------
    ValueError
        Đầu vào không hợp lệ, sai shape, hoặc không hữu hạn.
        Hệ phương trình chuẩn không có nghiệm duy nhất theo dung sai.

    Complexity
    ----------
    O(n) cho mô hình hai tham số.
    """
    if np.iscomplexobj(x) or np.iscomplexobj(y):
        raise ValueError('x và y phải là vector thực.')
    xv = np.array(x, dtype=np.float64, copy=True)
    yv = np.array(y, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(xv)) or not np.all(np.isfinite(yv)):
        raise ValueError('x và y phải hữu hạn.')
    if xv.ndim != 1 or yv.ndim != 1 or xv.shape != yv.shape or (xv.size < 2):
        raise ValueError('x và y phải là vector 1D cùng độ dài, ít nhất 2 phần tử.')
    X = np.zeros((xv.size, 2), dtype=np.float64)
    for i in range(xv.size):
        X[i, 0] = 1.0
        X[i, 1] = xv[i]
    Xt = transpose(X)
    XtX = multiply(Xt, X)
    Xty = multiply(Xt, yv.reshape((-1, 1)))
    w = solve_linear_system(XtX, Xty)[:, 0]
    y_hat = np.zeros_like(yv)
    for i in range(xv.size):
        y_hat[i] = w[0] + w[1] * xv[i]
    mse = float(np.sum((yv - y_hat) ** 2) / xv.size)
    return (w, y_hat, mse)
