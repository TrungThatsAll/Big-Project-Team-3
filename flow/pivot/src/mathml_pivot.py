"""Thư viện toán học cho Máy học (mlmath) - Phiên bản Pilot (Mục A7).

Cung cấp các hàm toán học tự cài đặt bằng Python thuần và cấu trúc mảng cơ bản
của NumPy, tuân thủ nghiêm ngặt RULES.md (không dùng hàm giải sẵn bị cấm).
"""

from __future__ import annotations

import numpy as np


def _validate_2d_real_matrix(M: np.ndarray, name: str) -> np.ndarray:
    """Kiểm tra và tạo bản sao float64 cho ma trận thực 2D hợp lệ.

    Parameters
    ----------
    M : np.ndarray
        Đối tượng đầu vào cần kiểm tra và chuyển đổi sang mảng 2D `np.float64`.
    name : str
        Tên ma trận dùng trong thông báo lỗi (ví dụ: 'A', 'B').

    Returns
    -------
    np.ndarray
        Bản sao độc lập kiểu `np.float64` có `ndim == 2`, không rỗng và hữu hạn.

    Raises
    ------
    ValueError
        Nếu đầu vào là số phức, không thể chuyển sang số thực, không phải mảng 2D,
        rỗng, hoặc chứa giá trị `NaN` / `inf`.
    """
    raw = np.asarray(M)
    if np.iscomplexobj(raw):
        raise ValueError(
            f"Ma trận {name} phải chứa số thực, không hỗ trợ số phức."
        )

    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Ma trận {name} phải chứa các phần tử số thực hợp lệ."
        ) from exc

    if arr.ndim != 2:
        raise ValueError(
            f"Ma trận {name} phải là mảng 2D (ndim == 2), "
            f"nhưng nhận được ndim == {arr.ndim} với shape {arr.shape}."
        )

    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"Ma trận {name} không được rỗng (nhận được shape {arr.shape})."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Ma trận {name} chứa giá trị không hợp lệ (NaN hoặc inf)."
        )

    return arr


def matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính tích hai ma trận thực C = A * B bằng vòng lặp cơ bản.

    Công thức toán học
    ------------------
    Với :math:`A \in \mathbb{R}^{m \times n}` và
    :math:`B \in \mathbb{R}^{n \times p}`, ma trận tích
    :math:`C = A \cdot B \in \mathbb{R}^{m \times p}` có phần tử:

    .. math::
        C_{ij} = \sum_{k=0}^{n-1} A_{ik} \cdot B_{kj},
        \quad \forall i \in \{0, \dots, m-1\},\; j \in \{0, \dots, p-1\}

    Parameters
    ----------
    A : np.ndarray
        Ma trận thực 2D có kích thước ``(m, n)``.
    B : np.ndarray
        Ma trận thực 2D có kích thước ``(n, p)``.

    Returns
    -------
    np.ndarray
        Ma trận tích ``C`` kiểu ``np.float64`` có kích thước ``(m, p)``.

    Raises
    ------
    ValueError
        - Nếu ``A`` hoặc ``B`` không phải mảng 2D (``ndim != 2``).
        - Nếu ``A`` hoặc ``B`` rỗng, chứa số phức hoặc chứa ``NaN`` / ``inf``.
        - Nếu số cột của ``A`` khác số hàng của ``B`` (``A.shape[1] != B.shape[0]``).

    Complexity
    ----------
    - Thời gian: :math:`O(m \cdot n \cdot p)` (hoặc :math:`O(n^3)` với ma trận vuông).
    - Không gian phụ trợ: :math:`O(m \cdot p)` cho ma trận kết quả ``C``
      (và bản sao an toàn của ``A``, ``B``).
    """
    A_copy = _validate_2d_real_matrix(A, "A")
    B_copy = _validate_2d_real_matrix(B, "B")

    m, n_a = A_copy.shape
    n_b, p = B_copy.shape

    if n_a != n_b:
        raise ValueError(
            f"Không thể nhân ma trận: số cột của A ({n_a}) không khớp "
            f"số hàng của B ({n_b}) [A.shape={A_copy.shape}, B.shape={B_copy.shape}]."
        )

    C = np.zeros((m, p), dtype=np.float64)

    for i in range(m):
        for j in range(p):
            total = 0.0
            for k in range(n_a):
                total += A_copy[i, k] * B_copy[k, j]
            C[i, j] = total

    return C
