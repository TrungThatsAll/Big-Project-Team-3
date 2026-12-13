"""Unit tests cho Pilot (Mục A7): matrix_multiply đối chiếu Oracle độc lập."""

"""Unit tests cho Pilot (Mục A7): matrix_multiply đối chiếu Oracle độc lập."""

import sys
from pathlib import Path

import numpy as np
import pytest

PIVOT_SRC = str(Path(__file__).resolve().parents[1] / "src")
if PIVOT_SRC not in sys.path:
    sys.path.insert(0, PIVOT_SRC)

from mathml_pivot import matrix_multiply



def test_oracle1_manual_rectangular() -> None:
    """Oracle 1: Tính tay ma trận chữ nhật 2x3 nhân 3x2."""
    A = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
    B = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float64)
    expected = np.array([[58.0, 64.0], [139.0, 154.0]], dtype=np.float64)

    result = matrix_multiply(A, B)
    assert result.shape == (2, 2)
    assert result.dtype == np.float64
    assert np.allclose(result, expected, rtol=1e-6, atol=1e-8)


def test_oracle2_algebraic_properties() -> None:
    """Oracle 2: Tính chất đại số với ma trận đơn vị và ma trận không."""
    A = np.array([[2.5, -1.0, 4.0], [0.0, 3.5, -2.0]], dtype=np.float64)
    I_m = np.eye(2, dtype=np.float64)
    I_n = np.eye(3, dtype=np.float64)
    Z = np.zeros((3, 4), dtype=np.float64)

    assert np.allclose(matrix_multiply(A, I_n), A, rtol=1e-6, atol=1e-8)
    assert np.allclose(matrix_multiply(I_m, A), A, rtol=1e-6, atol=1e-8)

    res_zero = matrix_multiply(A, Z)
    assert res_zero.shape == (2, 4)
    assert np.allclose(res_zero, np.zeros((2, 4)), rtol=1e-6, atol=1e-8)


def test_oracle3_random_seed_42() -> None:
    """Oracle 3: Đối chiếu với toán tử chuẩn @ trên dữ liệu ngẫu nhiên seed=42."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 5))
    B = rng.standard_normal((5, 3))

    expected = A @ B
    result = matrix_multiply(A, B)

    assert result.shape == expected.shape
    assert result.dtype == np.float64
    assert np.allclose(result, expected, rtol=1e-6, atol=1e-8)


def test_edge_1x1_and_row_col_vectors() -> None:
    """Biên 1 & 2: Ma trận 1x1, hàng x cột (1xn * nx1) và cột x hàng (nx1 * 1xn)."""
    # 1x1
    res_1x1 = matrix_multiply(np.array([[3.0]]), np.array([[4.0]]))
    assert res_1x1.ndim == 2
    assert res_1x1.shape == (1, 1)
    assert np.allclose(res_1x1, np.array([[12.0]]), rtol=1e-6, atol=1e-8)

    # 1xn * nx1 -> (1, 1)
    row_vec = np.array([[1.0, 2.0, 3.0]])
    col_vec = np.array([[4.0], [5.0], [6.0]])
    res_dot = matrix_multiply(row_vec, col_vec)
    assert res_dot.shape == (1, 1)
    assert np.allclose(res_dot, row_vec @ col_vec, rtol=1e-6, atol=1e-8)

    # nx1 * 1xn -> (n, n)
    res_outer = matrix_multiply(col_vec, row_vec)
    assert res_outer.shape == (3, 3)
    assert np.allclose(res_outer, col_vec @ row_vec, rtol=1e-6, atol=1e-8)


def test_edge_dimension_mismatch_and_invalid_ndim() -> None:
    """Biên 3 & 4: Lệch chiều nhân và sai số chiều (1D, 3D) ném ValueError."""
    A = np.ones((2, 3))
    B = np.ones((2, 3))
    with pytest.raises(ValueError, match="không khớp"):
        matrix_multiply(A, B)

    with pytest.raises(ValueError, match="2D"):
        matrix_multiply(np.array([1.0, 2.0, 3.0]), np.ones((3, 1)))

    with pytest.raises(ValueError, match="2D"):
        matrix_multiply(np.ones((2, 2, 2)), np.ones((2, 2)))


def test_edge_empty_nan_inf() -> None:
    """Biên 5: Mảng rỗng, NaN, inf phải ném ValueError."""
    with pytest.raises(ValueError, match="rỗng"):
        matrix_multiply(np.empty((0, 3)), np.ones((3, 2)))

    with pytest.raises(ValueError, match="NaN|inf"):
        matrix_multiply(np.array([[1.0, np.nan]]), np.array([[1.0], [2.0]]))

    with pytest.raises(ValueError, match="NaN|inf"):
        matrix_multiply(np.array([[1.0, 2.0]]), np.array([[np.inf], [2.0]]))


def test_immutability() -> None:
    """Đảm bảo hàm không làm biến đổi (mutate) mảng đầu vào A và B."""
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    B = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
    A_orig = A.copy()
    B_orig = B.copy()

    _ = matrix_multiply(A, B)

    assert np.array_equal(A, A_orig)
    assert np.array_equal(B, B_orig)
