"""Bài 4: hàm mất mát hồi quy ridge L(w) = ||Xw - y||^2 + lam ||w||^2 (không chia n)."""
import numpy as np
import pytest

from ch3calc import (is_positive_definite, numerical_gradient, numerical_hessian, ridge_grad, ridge_hessian,
                     ridge_loss, ridge_solve, solve_gauss, det_gauss)

X = np.array([[1, 1], [1, 2], [1, 3], [1, 4]], dtype=float)
y = np.array([2, 3, 5, 7], dtype=float)
LAM = 0.1


def test_loss_hand_value():
    # w=(0,0): L = ||y||^2 = 4+9+25+49 = 87
    assert np.isclose(ridge_loss(X, y, np.zeros(2), LAM), 87.0)


def test_grad_hand_values():
    assert np.allclose(ridge_grad(X, y, np.array([0.0, 0.0]), LAM), [-34.0, -102.0], atol=1e-12)
    assert np.allclose(ridge_grad(X, y, np.array([1.0, 0.5]), LAM), [-15.8, -51.9], atol=1e-12)


def test_grad_vs_numeric_random():
    rng = np.random.default_rng(5)
    for _ in range(5):
        w = rng.normal(size=2)
        num = numerical_gradient(lambda t: ridge_loss(X, y, t, LAM), w)
        assert np.linalg.norm(ridge_grad(X, y, w, LAM) - num) / np.linalg.norm(num) < 1e-6


def test_hessian_hand_value_and_numeric():
    H = ridge_hessian(X, LAM)
    assert np.allclose(H, [[8.2, 20.0], [20.0, 60.2]], atol=1e-12)
    num = numerical_hessian(lambda t: ridge_loss(X, y, t, LAM), np.array([0.3, -0.2]))
    assert np.allclose(H, num, atol=1e-4)


def test_hessian_positive_definite_sylvester_and_eigen():
    H = ridge_hessian(X, LAM)
    assert is_positive_definite(H)
    assert np.all(np.linalg.eigvalsh(H) > 0)             # oracle độc lập (chỉ trong test)
    assert np.isclose(det_gauss(H), 93.64, atol=1e-9)


def test_solution_matches_closed_form_and_zero_gradient():
    w = ridge_solve(X, y, LAM)
    assert np.allclose(w, [0.07261854, 1.6702264], atol=1e-7)                      # tính tay/ NumPy
    assert np.allclose(w, np.linalg.solve(X.T @ X + LAM * np.eye(2), X.T @ y), atol=1e-10)
    assert np.allclose(ridge_grad(X, y, w, LAM), 0.0, atol=1e-9)


def test_lambda_zero_with_dependent_columns_is_not_pd():
    Xd = np.array([[1, 2], [2, 4], [3, 6.0]])            # cột 2 = 2 * cột 1
    assert not is_positive_definite(ridge_hessian(Xd, 0.0))
    assert is_positive_definite(ridge_hessian(Xd, 0.5))  # lam > 0 cứu được


def test_single_sample_and_shape_errors():
    assert ridge_grad(np.array([[1.0, 2.0]]), np.array([3.0]), np.zeros(2), 0.0).shape == (2,)
    with pytest.raises(ValueError):
        ridge_loss(X, y[:3], np.zeros(2), LAM)           # lệch (X, y)
    with pytest.raises(ValueError):
        ridge_loss(X, y, np.zeros(3), LAM)               # lệch w
    with pytest.raises(ValueError):
        ridge_loss(X, y, np.zeros(2), -1.0)              # lam < 0


def test_not_mutating():
    Xc, yc, w = X.copy(), y.copy(), np.array([1.0, 2.0])
    ridge_grad(Xc, yc, w, LAM); ridge_solve(Xc, yc, LAM)
    assert np.array_equal(Xc, X) and np.array_equal(yc, y) and np.array_equal(w, [1.0, 2.0])


# ---- bộ giải tuyến tính nhỏ dùng cho ridge (tự cài, đối chiếu np.linalg) ----
def test_det_and_solve_vs_numpy():
    rng = np.random.default_rng(11)
    for n in (1, 2, 4, 6):
        A = rng.normal(size=(n, n)); b = rng.normal(size=n)
        assert np.isclose(det_gauss(A), np.linalg.det(A), rtol=1e-9, atol=1e-9)
        assert np.allclose(solve_gauss(A, b), np.linalg.solve(A, b), atol=1e-8)


def test_det_needs_pivoting_and_singular():
    assert np.isclose(det_gauss(np.array([[0.0, 1.0], [1.0, 0.0]])), -1.0)    # phải đổi hàng
    assert det_gauss(np.array([[1.0, 2.0], [2.0, 4.0]])) == 0.0
    with pytest.raises(ValueError):
        solve_gauss(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([1.0, 2.0]))
