"""Bài 2: quy tắc chuỗi và quy tắc tích (quy ước lớp: grad f là ma trận n x m)."""
from __future__ import annotations

import numpy as np

from ._validation import finite_array


def _mat(a: np.ndarray, name: str) -> np.ndarray:
    m = finite_array(a, "a")
    if m.ndim != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều, nhận ndim={m.ndim}")
    return m


def chain_rule(grad_f: np.ndarray, grad_g_at_f: np.ndarray) -> np.ndarray:
    """Quy tắc chuỗi: grad_x g(f(x)) = grad_x f(x) @ grad_f g(f(x)).

    f: R^n -> R^k  =>  grad_f  có shape (n, k);   g: R^k -> R^m  =>  grad_g_at_f có shape (k, m).
    Kết quả shape (n, m). KHÔNG giao hoán: đảo thứ tự gây lệch chiều => ValueError.  O(n k m).
    """
    A, B = _mat(grad_f, "grad_f"), _mat(grad_g_at_f, "grad_g_at_f")
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"không nhân được: {A.shape} @ {B.shape} (cần cột của grad_f = hàng của grad_g)")
    return A @ B


def product_rule(grad_f: np.ndarray, grad_g: np.ndarray, f_val: np.ndarray, g_val: np.ndarray) -> np.ndarray:
    """Quy tắc tích: grad_x (f(x)^T g(x)) = grad_f @ g + grad_g @ f.

    f, g: R^n -> R^k (cùng chiều); grad_f, grad_g có shape (n, k); f_val, g_val có shape (k,).
    Kết quả shape (n,).
    
    Độ phức tạp: O(nk).
    """
    Gf, Gg = _mat(grad_f, "grad_f"), _mat(grad_g, "grad_g")
    f, g = finite_array(f_val, "f_val"), finite_array(g_val, "g_val")
    if Gf.shape != Gg.shape:
        raise ValueError(f"grad_f {Gf.shape} và grad_g {Gg.shape} phải cùng shape")
    k = Gf.shape[1]
    if f.shape != (k,) or g.shape != (k,):
        raise ValueError(f"f_val, g_val phải có shape ({k},), nhận {f.shape}, {g.shape}")
    return Gf @ g + Gg @ f
