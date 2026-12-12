"""
Chương 2 – Bài 2.3: Trực giao hóa Gram–Schmidt và phân rã QR

Bài toán:
    Cho A ∈ R^{m×n} (m ≥ n) với các cột độc lập tuyến tính.
    1. Trực giao hóa các cột → Q ∈ R^{m×n} có cột trực chuẩn, R ∈ R^{n×n} tam giác trên.
    2. A = Q R.
    3. Bình phương tối thiểu: min ‖Ax - b‖₂ → giải R x = Qᵀ b.

Công thức (modified Gram–Schmidt, có trực giao hóa lại 1 lần):
    vⱼ = aⱼ - Σ_{i<j} ⟨aⱼ, qᵢ⟩ qᵢ
    rⱼⱼ = ‖vⱼ‖₂,  qⱼ = vⱼ / rⱼⱼ

Tuân thủ RULES.md:
  - Không dùng np.linalg.norm, np.linalg.qr, np.linalg.eigh, scipy.linalg.*
  - Chỉ dùng phép toán phần tử, np.sqrt và vòng lặp
  - Luôn kiểm tra ndim/shape; không mutate đầu vào
"""

import numpy as np


def _as_matrix(A: np.ndarray, name: str = "A") -> np.ndarray:
    """Kiểm tra mảng thực 2D hữu hạn và trả bản sao float64; O(m·n)."""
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


def modified_gram_schmidt(
    A: np.ndarray,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Phân rã QR bằng Gram–Schmidt cải tiến (một lần trực giao hóa lại).

    Công thức:
        vⱼ = aⱼ - Σ_{i<j} ⟨aⱼ, qᵢ⟩ qᵢ
        qⱼ = vⱼ / ‖vⱼ‖₂ ,  rⱼⱼ = ‖vⱼ‖₂ ,  rᵢⱼ = ⟨aⱼ, qᵢ⟩
        A = Q R,  Qᵀ Q = Iₙ,  R tam giác trên với đường chéo dương.

    Parameters
    ----------
    A : np.ndarray, shape (m, n)
        Ma trận đầu vào, m ≥ n, các cột độc lập tuyến tính.
    tol : float
        Ngưỡng coi ‖vⱼ‖ là 0 (cột phụ thuộc tuyến tính).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (Q shape (m, n), R shape (n, n)).

    Raises
    ------
    ValueError
        Nếu A không 2D/hữu hạn, m < n, hoặc các cột phụ thuộc tuyến tính
        theo ngưỡng ``tol``.

    Complexity
    ----------
    O(m·n²).
    """
    M = _as_matrix(A)
    m, n = M.shape
    if m < n:
        raise ValueError(f"Cần m >= n để phân rã QR, nhận shape={M.shape}.")

    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)

    for j in range(n):
        v = M[:, j].copy()
        for i in range(j):
            r = float(np.sum(Q[:, i] * M[:, j]))
            R[i, j] = r
            v -= r * Q[:, i]

        # Trực giao hóa lại một lần để giảm mất trực giao do làm tròn.
        for i in range(j):
            corr = float(np.sum(Q[:, i] * v))
            R[i, j] += corr
            v -= corr * Q[:, i]

        r_jj = float(np.sqrt(np.sum(v * v)))
        if r_jj <= tol:
            raise ValueError(
                f"Cột {j} phụ thuộc tuyến tính (‖v‖={r_jj:.3e} ≤ tol={tol:.1e})."
            )
        Q[:, j] = v / r_jj
        R[j, j] = r_jj

    return Q, R


def least_squares_qr(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    """Giải bình phương tối thiểu bằng phân rã QR.

    Công thức:
        min_x ‖A x - b‖₂  →  R x = Qᵀ b  (R tam giác trên)

    Parameters
    ----------
    A : np.ndarray, shape (m, n)
        Ma trận thiết kế, m ≥ n, hạng đầy đủ theo cột.
    b : np.ndarray, shape (m,)
        Vector quan sát.
    tol : float
        Ngưỡng phụ thuộc tuyến tính khi phân rã QR.

    Returns
    -------
    np.ndarray, shape (n,)
        Nghiệm bình phương tối thiểu.

    Raises
    ------
    ValueError
        Nếu shape không khớp hoặc A không hạng đầy đủ theo cột.

    Complexity
    ----------
    O(m·n²).
    """
    Q, R = modified_gram_schmidt(A, tol=tol)
    b_arr = _as_vector(b, n=Q.shape[0])
    n = R.shape[0]

    y = np.array([float(np.sum(Q[:, i] * b_arr)) for i in range(n)])
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = y[i] - float(np.sum(R[i, i + 1:] * x[i + 1:]))
        x[i] = s / R[i, i]

    return x


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    A = np.array([[3.0, 4.0], [0.0, 5.0]])
    Q, R = modified_gram_schmidt(A)

    print("=" * 60)
    print("Chương 2 – Bài 2.3: Gram–Schmidt & QR")
    print("=" * 60)
    print(f"\nA =\n{A}")
    print(f"\nQ =\n{Q}")
    print(f"\nR =\n{R}")
    print(f"\nA = QR: {np.allclose(Q @ R, A)}")
    print(f"Qᵀ Q = I: {np.allclose(Q.T @ Q, np.eye(2))}")

    rng = np.random.default_rng(42)
    X = np.column_stack([np.ones(30), rng.normal(size=30)])
    y = 2.0 + 3.0 * X[:, 1] + rng.normal(0, 0.1, size=30)
    w = least_squares_qr(X, y)
    print(f"\nHồi quy bằng QR: w = {w}")
    print(f"Residual norm = {np.sqrt(np.sum((X @ w - y) ** 2)):.6f}")
