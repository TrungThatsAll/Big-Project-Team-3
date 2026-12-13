"""
Chương 2 – Bài 2.4: Phân rã Cholesky và giải hệ xác định dương

Bài toán:
    Cho A ∈ R^{n×n} đối xứng, xác định dương (SPD).
    1. Phân rã A = L Lᵀ với L tam giác dưới, đường chéo dương.
    2. Giải A x = b bằng thay thế tiến (L y = b) và thay thế lùi (Lᵀ x = y).

Công thức:
    lⱼⱼ = sqrt(aⱼⱼ - Σ_{k<j} lⱼₖ²)
    lᵢⱼ = (aᵢⱼ - Σ_{k<j} lᵢₖ lⱼₖ) / lⱼⱼ      (i > j)

Tuân thủ RULES.md:
  - Không dùng np.linalg.cholesky, np.linalg.solve, np.linalg.inv
  - Chỉ dùng phép toán phần tử, np.sqrt và vòng lặp
  - Luôn kiểm tra ndim/shape; không mutate đầu vào
"""

import numpy as np


def _as_matrix(A: np.ndarray, name: str = "A") -> np.ndarray:
    """Kiểm tra mảng thực 2D hữu hạn và trả bản sao float64; O(n²)."""
    raw = np.asarray(A)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2D, nhận ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


def _as_vector(b: np.ndarray, name: str = "b", n: int | None = None) -> np.ndarray:
    """Kiểm tra vector thực 1D hữu hạn; O(n)."""
    raw = np.asarray(b)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận ndim={arr.ndim}.")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} phải có {n} phần tử, nhận {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


def cholesky(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Phân rã Cholesky A = L Lᵀ cho ma trận đối xứng xác định dương.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Ma trận đối xứng xác định dương.
    tol : float
        Ngưỡng coi pivot là 0 (ma trận không xác định dương).

    Returns
    -------
    np.ndarray, shape (n, n)
        L tam giác dưới, đường chéo dương, thỏa L Lᵀ = A.

    Raises
    ------
    ValueError
        Nếu A không vuông, không đối xứng (theo ``tol``), chứa NaN/inf,
        hoặc không xác định dương.

    Complexity
    ----------
    O(n³).
    """
    M = _as_matrix(A)
    n, k = M.shape
    if n != k:
        raise ValueError(f"A phải là ma trận vuông, nhận shape={M.shape}.")
    if not np.allclose(M, M.T, atol=tol, rtol=0.0):
        raise ValueError("A phải là ma trận đối xứng.")

    L = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        s = M[j, j] - float(np.sum(L[j, :j] * L[j, :j]))
        if s <= tol:
            raise ValueError(
                f"Ma trận không xác định dương tại j={j} (pivot={s:.3e})."
            )
        L[j, j] = float(np.sqrt(s))
        for i in range(j + 1, n):
            val = M[i, j] - float(np.sum(L[i, :j] * L[j, :j]))
            L[i, j] = val / L[j, j]

    return L


def solve_cholesky(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    """Giải hệ A x = b với A đối xứng xác định dương bằng Cholesky.

    Công thức:
        A = L Lᵀ,  L y = b (thay thế tiến),  Lᵀ x = y (thay thế lùi).

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Ma trận đối xứng xác định dương.
    b : np.ndarray, shape (n,)
        Vector vế phải.
    tol : float
        Ngưỡng xác định dương.

    Returns
    -------
    np.ndarray, shape (n,)
        Nghiệm của hệ.

    Raises
    ------
    ValueError
        Nếu shape không khớp hoặc A không xác định dương.

    Complexity
    ----------
    O(n³).
    """
    L = cholesky(A, tol=tol)
    n = L.shape[0]
    b_arr = _as_vector(b, n=n)

    # Thay thế tiến: L y = b.
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = (b_arr[i] - float(np.sum(L[i, :i] * y[:i]))) / L[i, i]

    # Thay thế lùi: Lᵀ x = y.
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = y[i] - float(np.sum(L[i + 1:, i] * x[i + 1:]))
        x[i] = s / L[i, i]

    return x


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    b = np.array([10.0, 8.0])
    L = cholesky(A)
    x = solve_cholesky(A, b)

    print("=" * 60)
    print("Chương 2 – Bài 2.4: Cholesky & giải hệ SPD")
    print("=" * 60)
    print(f"\nA =\n{A}")
    print(f"\nL =\n{L}")
    print(f"\nL Lᵀ = A: {np.allclose(L @ L.T, A)}")
    print(f"\nb = {b}")
    print(f"x = {x}")
    print(f"A x - b (norm) = {np.sqrt(np.sum((A @ x - b) ** 2)):.3e}")
