"""Dữ liệu của 5 bài (hàm + đạo hàm giải tích tính tay) – dùng cho test và vẽ hình."""
from __future__ import annotations

import numpy as np
from ._validation import finite_array


def _point(p: np.ndarray, n: int) -> np.ndarray:
    """Vector thực hữu hạn shape (n,); O(n).

    Parameters
    ----------
    p : array_like, shape (n,), số thực hữu hạn
        Tham số theo công thức ở trên.
    n : int, số phần tử yêu cầu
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
    p = finite_array(p, "p")
    if p.shape != (n,):
        raise ValueError(f"cần vector shape ({n},), nhận {p.shape}")
    return p

# ---- Bài 1: f(x1,x2,x3) = x1^2 + 2 x1 x2 + 3 x2^2 - x2 x3 + x3^2 ----
def f1(x: np.ndarray) -> float:
    """f(x)=x₁²+2x₁x₂+3x₂²−x₂x₃+x₃²; (3,) → scalar; O(1).

    Parameters
    ----------
    x : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    x = _point(x, 3)
    x1, x2, x3 = x
    return float(x1**2 + 2*x1*x2 + 3*x2**2 - x2*x3 + x3**2)


def grad_f1(x: np.ndarray) -> np.ndarray:
    """Gradient f1: (2x₁+2x₂, 2x₁+6x₂−x₃, −x₂+2x₃); (3,) → (3,); O(1).

    Parameters
    ----------
    x : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (3,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    x = _point(x, 3)
    x1, x2, x3 = x
    return np.array([2*x1 + 2*x2, 2*x1 + 6*x2 - x3, -x2 + 2*x3])


def hess_f1(x: np.ndarray) -> np.ndarray:
    """Hessian hằng của f1; (3,) → (3,3); O(1).
H = [[2,2,0],[2,6,-1],[0,-1,2]].

    Parameters
    ----------
    x : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (3,3)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    x = _point(x, 3)
    return np.array([[2.0, 2.0, 0.0], [2.0, 6.0, -1.0], [0.0, -1.0, 2.0]])


# ---- Bài 2a: f(x,y,z) = (xy, y+z, z); g(u,v,w) = (u+w, v*w) ----
def f2a(p: np.ndarray) -> np.ndarray:
    """f(x,y,z)=(xy,y+z,z); (3,) → (3,); O(1).

    Parameters
    ----------
    p : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (3,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 3)
    x, y, z = p
    return np.array([x*y, y + z, z])


def grad_f2a(p: np.ndarray) -> np.ndarray:           # 3x3: cột j = gradient của f_j
    """Gradient n×m của f2a; (3,) → (3,3); O(1).
G = [[y,0,0],[x,1,0],[0,1,1]].

    Parameters
    ----------
    p : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (3,3)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 3)
    x, y, z = p
    return np.array([[y, 0.0, 0.0], [x, 1.0, 0.0], [0.0, 1.0, 1.0]])


def g2a(q: np.ndarray) -> np.ndarray:
    """g(u,v,w)=(u+w,vw); (3,) → (2,); O(1).

    Parameters
    ----------
    q : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    q = _point(q, 3)
    u, v, w = q
    return np.array([u + w, v*w])


def grad_g2a(q: np.ndarray) -> np.ndarray:           # 3x2
    """Gradient n×m của g2a; (3,) → (3,2); O(1).
G = [[1,0],[0,w],[1,v]].

    Parameters
    ----------
    q : array_like, shape (3,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (3,2)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    q = _point(q, 3)
    u, v, w = q
    return np.array([[1.0, 0.0], [0.0, w], [1.0, v]])


# ---- Bài 2b: f(x,y) = (x^2, xy); g(x,y) = (y, x+y) ----
def f2b(p: np.ndarray) -> np.ndarray:
    """f(x,y)=(x²,xy); (2,) → (2,); O(1).

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    x, y = p
    return np.array([x**2, x*y])


def grad_f2b(p: np.ndarray) -> np.ndarray:           # 2x2
    """Gradient n×m của f2b; (2,) → (2,2); O(1).
G = [[2x,y],[0,x]].

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,2)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    x, y = p
    return np.array([[2*x, y], [0.0, x]])


def g2b(p: np.ndarray) -> np.ndarray:
    """g(x,y)=(y,x+y); (2,) → (2,); O(1).

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    x, y = p
    return np.array([y, x + y])


def grad_g2b(p: np.ndarray) -> np.ndarray:
    """Gradient hằng của g2b; (2,) → (2,2); O(1).
G = [[0,1],[1,1]].

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,2)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    return np.array([[0.0, 1.0], [1.0, 1.0]])


# ---- Bài 5: f(x,y) = e^x cos y ----
def f5(p: np.ndarray) -> float:
    """f(x,y)=exp(x)cos(y); (2,) → scalar; O(1).

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    return float(np.exp(p[0]) * np.cos(p[1]))


def grad_f5(p: np.ndarray) -> np.ndarray:
    """Gradient f5; (2,) → (2,); O(1).
g = (exp(x)cos(y), -exp(x)sin(y)).

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    return np.array([np.exp(p[0]) * np.cos(p[1]), -np.exp(p[0]) * np.sin(p[1])])


def hess_f5(p: np.ndarray) -> np.ndarray:
    """Hessian f5; (2,) → (2,2); O(1).
H = exp(x) [[cos(y),-sin(y)],[-sin(y),-cos(y)]].

    Parameters
    ----------
    p : array_like, shape (2,), số thực hữu hạn
        Tham số theo công thức ở trên.

    Returns
    -------
    ndarray, shape (2,2)

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1), kích thước cố định.
    """
    p = _point(p, 2)
    e, c, s = np.exp(p[0]), np.cos(p[1]), np.sin(p[1])
    return np.array([[e * c, -e * s], [-e * s, -e * c]])
