"""
Chương 2 – Bài 2.1: Không gian đa thức và Ánh xạ tuyến tính đạo hàm
Ánh xạ f: P3[x] -> P2[x],  f(p) = p'

Tuân thủ RULES.md:
  - Không dùng np.linalg.inv, scipy.linalg.null_space
  - Nghịch đảo ma trận và hạt nhân tính bằng Gauss-Jordan tự cài đặt
  - Luôn kiểm tra ndim và shape ở đầu hàm
  - Không mutate mảng đầu vào
"""

import numpy as np


def _as_matrix(A: np.ndarray, name: str = "A") -> np.ndarray:
    """Kiểm tra mảng thực 2D hữu hạn và trả bản sao float64; O(m*n)."""
    raw = np.asarray(A)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là ma trận 2 chiều, nhận ndim={arr.ndim}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


# ---------------------------------------------------------------------------
# Hàm tiện ích: Gauss-Jordan RREF
# ---------------------------------------------------------------------------

def rref_and_pivots(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    """Đưa ma trận về dạng bậc thang rút gọn (RREF) bằng khử Gauss-Jordan.

    Công thức: Biến đổi sơ cấp trên hàng đưa A về dạng:
        - Mỗi hàng khác 0 có phần tử trụ (pivot) = 1.
        - Phần tử trụ là phần tử duy nhất khác 0 trên cột đó.

    Args:
        A (np.ndarray): Ma trận đầu vào kích thước (m, n).
        tol (float): Ngưỡng để coi một phần tử là 0.

    Returns:
        tuple[np.ndarray, list[int]]: (Ma trận RREF, danh sách chỉ số cột trụ).

    Raises:
        ValueError: Nếu A không phải ma trận 2 chiều.
    """
    M = _as_matrix(A)
    m, n = M.shape
    pivots: list[int] = []
    row = 0

    for col in range(n):
        if row >= m:
            break
        # Partial pivoting: chọn hàng có |phần tử| lớn nhất
        pivot_row = row + int(np.argmax(np.abs(M[row:, col])))
        if abs(M[pivot_row, col]) < tol:
            continue

        M[[row, pivot_row]] = M[[pivot_row, row]]   # hoán đổi hàng
        M[row] = M[row] / M[row, col]               # chuẩn hóa hàng trụ về 1

        for r in range(m):                           # khử toàn bộ cột
            if r != row:
                M[r] -= M[r, col] * M[row]

        pivots.append(col)
        row += 1

    M[np.abs(M) < tol] = 0.0
    return M, pivots


def inverse_matrix(P: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Tính nghịch đảo ma trận vuông bằng Gauss-Jordan trên ma trận bổ sung [P | I].

    Args:
        P (np.ndarray): Ma trận vuông kích thước (n, n).
        tol (float): Ngưỡng suy biến.

    Returns:
        np.ndarray: Ma trận nghịch đảo P^{-1} kích thước (n, n).

    Raises:
        ValueError: Nếu P không vuông hoặc suy biến.
    """
    P_arr = _as_matrix(P, "P")
    if P_arr.shape[0] != P_arr.shape[1]:
        raise ValueError("inverse_matrix: ma trận đầu vào phải là ma trận vuông.")

    n = P_arr.shape[0]
    aug = np.hstack([P_arr, np.eye(n, dtype=np.float64)])
    rref_aug, pivots = rref_and_pivots(aug, tol=tol)

    if pivots != list(range(n)):
        raise ValueError("Ma trận suy biến, không tồn tại nghịch đảo.")

    return rref_aug[:, n:]


# ---------------------------------------------------------------------------
# Hàm chính: phân tích ánh xạ đạo hàm
# ---------------------------------------------------------------------------

def analyze_polynomial_derivative() -> dict:
    """Phân tích ánh xạ đạo hàm f: P3[x] -> P2[x] dưới dạng ma trận.

    Cơ sở chính tắc:
        B1 = {1, x, x^2, x^3}  (không gian nguồn, dim=4)
        B2 = {1, x, x^2}       (không gian đích,  dim=3)
    Cơ sở mới:
        B1' = {x^3, x^2, x, 1}
        B2' = {x^2, x, 1}

    Quy trình:
        1. Lập ma trận A ∈ R^{3×4} trong cặp (B1, B2).
        2. Tìm cơ sở Im(f) và Ker(f) qua RREF.
        3. Kiểm chứng định lý số chiều: dim(Im) + dim(Ker) = 4.
        4. Tính ma trận chuyển cơ sở P1, P2 và A' = P2^{-1} A P1.

    Returns:
        dict với các khóa:
            A           : ma trận ánh xạ trong cơ sở chính tắc (3,4)
            im_basis    : cơ sở của Im(f), ma trận (3, dim_im)
            ker_basis   : cơ sở của Ker(f), ma trận (4, dim_ker)
            dim_im      : số chiều ảnh
            dim_ker     : số chiều hạt nhân
            P1          : ma trận chuyển cơ sở nguồn (4,4)
            P2          : ma trận chuyển cơ sở đích  (3,3)
            A_prime     : ma trận ánh xạ trong cơ sở mới (3,4)
    """
    # -----------------------------------------------------------------------
    # 1. Lập ma trận A: f(x^j) = j * x^{j-1}
    #    Cột j-1 (0-indexed từ j=0..3) của A là tọa độ f(x^j) trong B2
    # -----------------------------------------------------------------------
    A = np.zeros((3, 4), dtype=np.float64)
    for j in range(1, 4):          # f(x^0)=0 → cột 0 bằng 0
        A[j - 1, j] = float(j)    # f(x^j) = j*x^{j-1} → hàng j-1, cột j

    # -----------------------------------------------------------------------
    # 2. Hạng, Ảnh và Hạt nhân qua RREF
    # -----------------------------------------------------------------------
    rref_A, pivots = rref_and_pivots(A)

    # Im(f): span các cột trụ của A gốc
    im_basis = A[:, pivots]

    # Ker(f): các vector tự do
    free_cols = [c for c in range(A.shape[1]) if c not in pivots]
    ker_basis_list: list[np.ndarray] = []
    for fc in free_cols:
        vec = np.zeros(A.shape[1], dtype=np.float64)
        vec[fc] = 1.0
        for r, pc in enumerate(pivots):
            vec[pc] = -rref_A[r, fc]
        ker_basis_list.append(vec)

    ker_basis = (
        np.column_stack(ker_basis_list)
        if ker_basis_list
        else np.zeros((4, 0), dtype=np.float64)
    )

    # -----------------------------------------------------------------------
    # 3. Ma trận chuyển cơ sở và A'
    #    P1: đảo ngược thứ tự cột → flip left-right của I_4
    #    P2: flip left-right của I_3
    #    A' = P2^{-1} A P1
    # -----------------------------------------------------------------------
    P1 = np.fliplr(np.eye(4, dtype=np.float64))
    P2 = np.fliplr(np.eye(3, dtype=np.float64))
    P2_inv = inverse_matrix(P2)
    A_prime = P2_inv @ A @ P1

    return {
        "A": A,
        "im_basis": im_basis,
        "ker_basis": ker_basis,
        "dim_im": len(pivots),
        "dim_ker": ker_basis.shape[1],
        "P1": P1,
        "P2": P2,
        "A_prime": A_prime,
    }


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    res = analyze_polynomial_derivative()

    print("=" * 60)
    print("Chương 2 – Bài 2.1: Ánh xạ đạo hàm P3[x] → P2[x]")
    print("=" * 60)
    print("\nMa trận A (cơ sở chính tắc B1, B2):")
    print(res["A"])
    print(f"\ndim(Im f) = {res['dim_im']}")
    print("Cơ sở Im(f) [các cột trụ của A]:")
    print(res["im_basis"])
    print(f"\ndim(Ker f) = {res['dim_ker']}")
    print("Cơ sở Ker(f):")
    print(res["ker_basis"])
    print(f"\nKiểm định lý số chiều: {res['dim_im']} + {res['dim_ker']} = "
          f"{res['dim_im'] + res['dim_ker']} (cần = 4)")
    print("\nMa trận A' (cơ sở mới B1', B2'):")
    print(res["A_prime"])
