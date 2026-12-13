"""Kiểm thử Chương 2: ánh xạ đạo hàm (Bài 2.1) và PCA tự cài (Bài 2.2).

Oracle độc lập: tính tay, tính chất đại số và thư viện chuẩn (chỉ trong test).
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from ch2_cholesky import cholesky, solve_cholesky
from ch2_gram_schmidt import least_squares_qr, modified_gram_schmidt
from ch2_pca import CustomPCA, symmetric_eigh
from ch2_polynomial_derivative import (
    analyze_polynomial_derivative,
    inverse_matrix,
    rref_and_pivots,
)

ROOT = Path(__file__).resolve().parents[1] / "src"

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


def test_derivative_change_of_basis_consistent() -> None:
    """Oracle: A' = P2^-1 A P1, P1/P2 khả nghịch, A' cùng hạng với A."""
    res = analyze_polynomial_derivative()
    assert np.allclose(res["P1"] @ res["P1"].T, np.eye(4))
    assert np.allclose(res["P2"] @ res["P2"].T, np.eye(3))
    assert np.allclose(
        res["A_prime"], inverse_matrix(res["P2"]) @ res["A"] @ res["P1"]
    )
    assert len(rref_and_pivots(res["A_prime"])[1]) == res["dim_im"]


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


def test_symmetric_eigh_manual_2x2() -> None:
    """Oracle tính tay: [[1,1],[1,2]] → λ = (3 ± √5)/2."""
    A = np.array([[1.0, 1.0], [1.0, 2.0]])
    values, vectors = symmetric_eigh(A)
    expected = np.array([(3.0 + np.sqrt(5.0)) / 2.0, (3.0 - np.sqrt(5.0)) / 2.0])
    assert np.allclose(values, expected)
    assert np.allclose(vectors.T @ vectors, np.eye(2), atol=1e-12)
    assert np.allclose(vectors @ np.diag(values) @ vectors.T, A, atol=1e-12)


def test_symmetric_eigh_random_seed_is_invariant() -> None:
    """Bất biến (seed cố định): QᵀAQ chéo, Q trực giao, dựng lại được A."""
    rng = np.random.default_rng(404)
    M = rng.normal(size=(6, 6))
    A = M + M.T
    values, vectors = symmetric_eigh(A)
    assert np.allclose(vectors.T @ A @ vectors, np.diag(values), atol=1e-9)
    assert np.allclose(vectors @ np.diag(values) @ vectors.T, A, atol=1e-9)
    assert np.allclose(vectors.T @ vectors, np.eye(6), atol=1e-10)


def test_inverse_random_matches_numpy_oracle() -> None:
    """Oracle thư viện (seed cố định): P⁻¹ khớp np.linalg.inv."""
    rng = np.random.default_rng(77)
    P = rng.normal(size=(5, 5)) + 5.0 * np.eye(5)
    assert np.allclose(inverse_matrix(P), np.linalg.inv(P), atol=1e-10)


def test_inverse_requires_row_swap() -> None:
    """Biên: ma trận hoán vị [[0,1],[1,0]] vẫn khả nghịch."""
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.allclose(inverse_matrix(P), P)


# ---------------------------------------------------------------------------
# Bài 2.3 – Gram–Schmidt & QR
# ---------------------------------------------------------------------------


def test_gram_schmidt_manual_oracle() -> None:
    """Oracle tính tay: A tam giác trên → Q = I, R = A."""
    A = np.array([[3.0, 4.0], [0.0, 5.0]])
    Q, R = modified_gram_schmidt(A)
    assert np.allclose(Q, np.eye(2))
    assert np.allclose(R, A)


def test_gram_schmidt_properties_and_numpy_oracle() -> None:
    """Bất biến A=QR, QᵀQ=I; |R| khớp np.linalg.qr (seed cố định)."""
    rng = np.random.default_rng(2026)
    A = rng.normal(size=(12, 5))
    Q, R = modified_gram_schmidt(A)
    assert np.allclose(Q @ R, A, atol=1e-10)
    assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-10)
    assert np.allclose(R, np.triu(R))
    assert np.all(np.diag(R) > 0)
    _, r_np = np.linalg.qr(A)
    assert np.allclose(np.abs(R), np.abs(r_np), atol=1e-8)


def test_least_squares_qr_matches_lstsq_oracle() -> None:
    """Oracle thư viện: nghiệm QR khớp np.linalg.lstsq."""
    rng = np.random.default_rng(99)
    A = np.column_stack([np.ones(40), rng.normal(size=(40, 3))])
    b = A @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(0, 0.01, size=40)
    expected = np.linalg.lstsq(A, b, rcond=None)[0]
    assert np.allclose(least_squares_qr(A, b), expected, atol=1e-10)


def test_gram_schmidt_edge_cases() -> None:
    """Biên: cột phụ thuộc, cột 0, m<n, NaN, sai shape của b."""
    with pytest.raises(ValueError, match="phụ thuộc"):
        modified_gram_schmidt(np.array([[1.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(ValueError, match="phụ thuộc"):
        modified_gram_schmidt(np.array([[0.0], [0.0]]))
    with pytest.raises(ValueError):
        modified_gram_schmidt(np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]]))
    with pytest.raises(ValueError, match="NaN"):
        modified_gram_schmidt(np.array([[1.0, np.nan], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        least_squares_qr(np.eye(2), np.array([1.0, 2.0, 3.0]))


def test_gram_schmidt_does_not_mutate_input() -> None:
    """Bất biến: A không bị thay đổi."""
    A = np.array([[3.0, 4.0], [0.0, 5.0]])
    backup = A.copy()
    modified_gram_schmidt(A)
    assert np.array_equal(A, backup)


# ---------------------------------------------------------------------------
# Bài 2.4 – Cholesky
# ---------------------------------------------------------------------------


def test_cholesky_manual_oracle() -> None:
    """Oracle tính tay: A=[[4,2],[2,3]] → L=[[2,0],[1,√2]]."""
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    L = cholesky(A)
    assert np.allclose(L, [[2.0, 0.0], [1.0, np.sqrt(2.0)]])
    assert np.allclose(L @ L.T, A)


def test_cholesky_matches_numpy_oracle() -> None:
    """Oracle thư viện: L khớp np.linalg.cholesky (seed cố định)."""
    rng = np.random.default_rng(11)
    M = rng.normal(size=(8, 8))
    A = M @ M.T + 8.0 * np.eye(8)
    assert np.allclose(cholesky(A), np.linalg.cholesky(A), atol=1e-10)


def test_solve_cholesky_matches_numpy_oracle() -> None:
    """Oracle thư viện: nghiệm khớp np.linalg.solve và residual ≈ 0."""
    rng = np.random.default_rng(5)
    M = rng.normal(size=(6, 6))
    A = M @ M.T + 6.0 * np.eye(6)
    b = rng.normal(size=6)
    x = solve_cholesky(A, b)
    assert np.allclose(x, np.linalg.solve(A, b), atol=1e-10)
    assert np.allclose(A @ x, b, atol=1e-10)


def test_cholesky_edge_cases() -> None:
    """Biên: không đối xứng, không xác định dương, 1×1, NaN, sai shape."""
    with pytest.raises(ValueError, match="đối xứng"):
        cholesky(np.array([[1.0, 2.0], [0.0, 1.0]]))
    with pytest.raises(ValueError, match="xác định dương"):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        cholesky(np.array([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="NaN"):
        cholesky(np.array([[np.nan]]))
    with pytest.raises(ValueError):
        solve_cholesky(np.eye(2), np.array([1.0, 2.0, 3.0]))
    assert np.allclose(cholesky(np.array([[9.0]])), [[3.0]])


def test_cholesky_does_not_mutate_input() -> None:
    """Bất biến: A không bị thay đổi."""
    A = np.array([[4.0, 2.0], [2.0, 3.0]])
    backup = A.copy()
    cholesky(A)
    solve_cholesky(A, np.array([1.0, 0.0]))
    assert np.array_equal(A, backup)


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


def _ch2_source_files() -> list[Path]:
    """Mọi file nguồn ch2_*.py (bỏ file test)."""
    return sorted(
        path for path in ROOT.glob("ch2_*.py") if not path.name.startswith("test_")
    )


def test_no_banned_solver_calls_in_ch2_source() -> None:
    """AST: mọi source ch2_*.py không gọi np.linalg.*, scipy.linalg.* hay sklearn."""
    for path in _ch2_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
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
        assert not offenders, f"{path.name} dùng hàm bị cấm: {offenders}"
