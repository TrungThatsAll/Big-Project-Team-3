"""Dữ liệu của 5 bài (hàm + đạo hàm giải tích tính tay) – dùng cho test và vẽ hình."""
from __future__ import annotations

import numpy as np

# ---- Bài 1: f(x1,x2,x3) = x1^2 + 2 x1 x2 + 3 x2^2 - x2 x3 + x3^2 ----
def f1(x: np.ndarray) -> float:
    x1, x2, x3 = x
    return float(x1**2 + 2*x1*x2 + 3*x2**2 - x2*x3 + x3**2)


def grad_f1(x: np.ndarray) -> np.ndarray:
    x1, x2, x3 = x
    return np.array([2*x1 + 2*x2, 2*x1 + 6*x2 - x3, -x2 + 2*x3])


def hess_f1(x: np.ndarray) -> np.ndarray:
    return np.array([[2.0, 2.0, 0.0], [2.0, 6.0, -1.0], [0.0, -1.0, 2.0]])


# ---- Bài 2a: f(x,y,z) = (xy, y+z, z); g(u,v,w) = (u+w, v*w) ----
def f2a(p: np.ndarray) -> np.ndarray:
    x, y, z = p
    return np.array([x*y, y + z, z])


def grad_f2a(p: np.ndarray) -> np.ndarray:           # 3x3: cột j = gradient của f_j
    x, y, z = p
    return np.array([[y, 0.0, 0.0], [x, 1.0, 0.0], [0.0, 1.0, 1.0]])


def g2a(q: np.ndarray) -> np.ndarray:
    u, v, w = q
    return np.array([u + w, v*w])


def grad_g2a(q: np.ndarray) -> np.ndarray:           # 3x2
    u, v, w = q
    return np.array([[1.0, 0.0], [0.0, w], [1.0, v]])


# ---- Bài 2b: f(x,y) = (x^2, xy); g(x,y) = (y, x+y) ----
def f2b(p: np.ndarray) -> np.ndarray:
    x, y = p
    return np.array([x**2, x*y])


def grad_f2b(p: np.ndarray) -> np.ndarray:           # 2x2
    x, y = p
    return np.array([[2*x, y], [0.0, x]])


def g2b(p: np.ndarray) -> np.ndarray:
    x, y = p
    return np.array([y, x + y])


def grad_g2b(p: np.ndarray) -> np.ndarray:
    return np.array([[0.0, 1.0], [1.0, 1.0]])


# ---- Bài 5: f(x,y) = e^x cos y ----
def f5(p: np.ndarray) -> float:
    return float(np.exp(p[0]) * np.cos(p[1]))


def grad_f5(p: np.ndarray) -> np.ndarray:
    return np.array([np.exp(p[0]) * np.cos(p[1]), -np.exp(p[0]) * np.sin(p[1])])


def hess_f5(p: np.ndarray) -> np.ndarray:
    e, c, s = np.exp(p[0]), np.cos(p[1]), np.sin(p[1])
    return np.array([[e * c, -e * s], [-e * s, -e * c]])
