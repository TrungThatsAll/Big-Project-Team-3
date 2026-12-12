"""Kiểm thử Chương 2: ánh xạ đạo hàm (Bài 2.1) và PCA tự cài (Bài 2.2).

Oracle độc lập: tính tay, tính chất đại số và thư viện chuẩn (chỉ trong test).
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from ch2_pca import CustomPCA, symmetric_eigh
from ch2_polynomial_derivative import (
    analyze_polynomial_derivative,
    inverse_matrix,
    rref_and_pivots,
)

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Bài 2.1 – Gauss-Jordan & ánh xạ đạo hàm
# ---------------------------------------------------------------------------


def test_rref_manual_oracle() -> None:
    """Oracle tính tay: RREF của ma trận 2x3 đã biết."""
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    rref, pivots = rref_and_pivots(A)
    assert pivots == [0]
    assert np.allclose(rref, [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])


def test_rref_pivots_match_matrix_rank() -> None:
    """Oracle thư viện: số pivot = hạng ma trận (100 ma trận ngẫu nhiên, seed cố định)."""
    rng = np.random.default_rng(2024)
    for _ in range(100):
        A = rng.normal(size=(5, 7))
        _, pivots = rref_and_pivots(A)
        assert len(pivots) == np.linalg.matrix_rank(A)


def test_inverse_oracle_and_identity() -> None:
    """Oracle tính tay + tính chất P @ P^-1 = I."""
    P = np.array([[4.0, 7.0], [2.0, 6.0]])
    expected = np.array([[0.6, -0.7], [-0.2, 0.4]])
    P_inv = inverse_matrix(P)
    assert np.allclose(P_inv, expected)
    assert np.allclose(P @ P_inv, np.eye(2), atol=1e-12)


def test_inverse_rejects_singular() -> None:
    """Biên: ma trận suy biến phải ném ValueError."""
    with pytest.raises(ValueError, match="suy biến"):
        inverse_matrix(np.array([[1.0, 2.0], [2.0, 4.0]]))


def test_inverse_requires_square_and_finite() -> None:
    """Biên: ma trận không vuông hoặc chứa NaN bị từ chối."""
    with pytest.raises(ValueError):
        inverse_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    with pytest.raises(ValueError, match="NaN"):
        inverse_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))


def test_rref_does_not_mutate_input() -> None:
    """Bất biến: mảng gốc không bị thay đổi."""
    A = np.array([[0.0, 2.0], [1.0, 3.0]])
    backup = A.copy()
    rref_and_pivots(A)
    assert np.array_equal(A, backup)


def test_derivative_map_ground_truth() -> None:
    """Oracle tính tay cho A, ảnh, hạt nhân và A'."""
    res = analyze_polynomial_derivative()
    assert np.allclose(
        res["A"],
        [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 3.0]],
    )
    assert (res["dim_im"], res["dim_ker"]) == (3, 1)
    assert res["dim_im"] + res["dim_ker"] == 4
    assert np.allclose(res["A"] @ res["ker_basis"], 0.0, atol=1e-12)
    assert np.allclose(
        res["A_prime"],
        [[3.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    )


# ---------------------------------------------------------------------------
# Bài 2.2 – PCA
# ---------------------------------------------------------------------------


def test_pca_manual_1d_projection() -> None:
    """Oracle tính tay: X cộng tuyến, k=1 → lambda=2, ratio=1."""
    X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    pca = CustomPCA(1).fit(X)
    assert np.allclose(pca.mean_, [2.0, 2.0])
    assert np.allclose(pca.explained_variance_, [2.0])
    assert np.allclose(pca.explained_variance_ratio_, [1.0])
    assert np.allclose(pca.reconstruction_error(X), 0.0, atol=1e-20)


def test_pca_eigenvalues_match_numpy_oracle() -> None:
    """Oracle thư viện: trị riêng PCA khớp np.linalg.eigh (seed cố định)."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
    pca = CustomPCA(3).fit(X)
    cov = np.cov(X, rowvar=False, ddof=1)
    expected = np.sort(np.linalg.eigh(cov)[0])[::-1][:3]
    assert np.allclose(pca.explained_variance_, expected, atol=1e-9)


def test_pca_components_orthonormal_and_full_rank_reconstructs() -> None:
    """Bất biến: WᵀW = I và k=d tái tạo chính xác."""
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, 4))
    pca = CustomPCA(4).fit(X)
    assert np.allclose(pca.components_.T @ pca.components_, np.eye(4), atol=1e-10)
    assert pca.reconstruction_error(X) < 1e-20


def test_pca_constant_data_ratio_is_zero() -> None:
    """Biên: dữ liệu hằng → phương sai 0, ratio toàn 0 thay vì chia 0."""
    X = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    pca = CustomPCA(2).fit(X)
    assert np.allclose(pca.explained_variance_ratio_, 0.0)


def test_pca_rejects_bad_parameters() -> None:
    """Biên: k không hợp lệ, N<2, dữ liệu NaN."""
    with pytest.raises(ValueError):
        CustomPCA(0)
    with pytest.raises(ValueError):
        CustomPCA(3).fit(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        CustomPCA(1).fit(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="NaN"):
        CustomPCA(1).fit(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_pca_transform_requires_fit_and_matching_dim() -> None:
    """Biên: gọi transform trước fit, hoặc sai số chiều."""
    with pytest.raises(RuntimeError):
        CustomPCA(1).transform(np.zeros((2, 2)))
    pca = CustomPCA(1).fit(np.array([[0.0, 0.0], [1.0, 2.0]]))
    with pytest.raises(ValueError):
        pca.transform(np.zeros((2, 3)))


def test_pca_does_not_mutate_input() -> None:
    """Bất biến: fit/transform không sửa X."""
    X = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 2.0]])
    backup = X.copy()
    pca = CustomPCA(1).fit(X)
    pca.transform(X)
    assert np.array_equal(X, backup)


def test_symmetric_eigh_rejects_nonsymmetric() -> None:
    """Biên: ma trận không đối xứng bị từ chối."""
    with pytest.raises(ValueError, match="đối xứng"):
        symmetric_eigh(np.array([[1.0, 2.0], [0.0, 1.0]]))


# ---------------------------------------------------------------------------
# RULES: không dùng hàm giải sẵn trong source Chương 2
# ---------------------------------------------------------------------------

BANNED_PREFIXES = ("np.linalg.", "scipy.linalg.", "sklearn.")


def _attribute_chain(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def test_no_banned_solver_calls_in_ch2_source() -> None:
    """AST: source Ch2 không gọi np.linalg.*, scipy.linalg.* hay sklearn."""
    for name in ("ch2_pca.py", "ch2_polynomial_derivative.py"):
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        chains = [
            _attribute_chain(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        ]
        offenders = [
            chain
            for chain in chains
            if chain.startswith(BANNED_PREFIXES)
        ]
        assert not offenders, f"{name} dùng hàm bị cấm: {offenders}"
