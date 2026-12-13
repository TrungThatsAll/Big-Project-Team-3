"""Kiểm tra tính lồi bằng Jensen và Hessian; tái sử dụng Ch2, Ch3."""
from typing import Callable
import numpy as np
from chapters.ch2_vector_spaces.src.ch2_pca import symmetric_eigh
from chapters.ch3_matrix_calculus.src.ch3calc import numerical_hessian


def sampled_jensen(f: Callable, low: np.ndarray, high: np.ndarray,
                   samples: int = 300, seed: int = 0, tol: float = 1e-8) -> bool:
    """Kiểm chứng Jensen trên hộp: f(tx+(1-t)y) <= tf(x)+(1-t)f(y).

    Parameters
    ----------
    f : callable, R^n -> R
    low, high : array_like, shape (n,)
    samples, seed : int
    tol : float, dung sai tuyệt đối
    Returns
    -------
    bool
        True nếu không phát hiện vi phạm trong mẫu, không phải chứng minh.
    Raises
    ------
    ValueError
        Hộp, số mẫu hoặc giá trị hàm không hợp lệ.
    Complexity
    ----------
    O(samples*n) và 3*samples lần gọi f.
    """
    lo, hi = (np.array(a, dtype=float, copy=True) for a in (low, high))
    if lo.ndim != 1 or not lo.size or lo.shape != hi.shape or not np.all(np.isfinite([lo,hi])) or np.any(lo>hi) or not isinstance(samples,int) or samples<1 or not np.isfinite(tol) or tol<0:
        raise ValueError('Hộp, số mẫu hoặc dung sai không hợp lệ')
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        x, y = rng.uniform(lo,hi), rng.uniform(lo,hi)
        t = rng.uniform()
        values = np.array([f(t*x+(1-t)*y),f(x),f(y)],dtype=float)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError('f phải trả scalar hữu hạn')
        if values[0] > t*values[1]+(1-t)*values[2]+tol:
            return False
    return True


def hessian_convexity(f: Callable, points: np.ndarray, delta: float = 1e-4,
                      tol: float = 1e-6) -> tuple[bool, np.ndarray]:
    """Kiểm chứng lambda_min(H_f(x)) >= -tol ở các điểm cho trước.

    Parameters
    ----------
    f : callable, R^n -> R
    points : array_like, shape (m,n)
    delta, tol : float
    Returns
    -------
    tuple[bool, ndarray]
        PSD tại mọi điểm mẫu, trị riêng nhỏ nhất tại từng điểm (m,).
    Raises
    ------
    ValueError
        Điểm không hợp lệ hoặc đạo hàm không hữu hạn.
    Complexity
    ----------
    O(m*n²) lần gọi f, cộng chi phí Jacobi Ch2.
    """
    p = np.array(points,dtype=float,copy=True)
    if p.ndim!=2 or not p.size or not np.all(np.isfinite(p)) or not np.isfinite(tol) or tol<0:
        raise ValueError('Điểm mẫu hoặc tol không hợp lệ')
    mins = np.array([min(symmetric_eigh(numerical_hessian(f,x,delta))[0]) for x in p])
    return bool(np.all(mins>=-tol)),mins
