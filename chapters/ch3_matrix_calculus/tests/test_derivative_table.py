"""Bài 3: bảng đạo hàm 9 hàm. Oracle: đạo hàm số (độc lập với công thức) + công thức đóng trong test."""
import numpy as np
import pytest

from ch3calc import (numerical_gradient, numerical_jacobian, grad_a_dot_x, grad_Ax, grad_quadratic_form,
                     grad_sq_residual, grad_trace_AX, grad_trace_XtAX, grad_aXb, grad_frobenius_sq,
                     grad_det, cofactor_matrix)

TOL = 1e-6


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    return dict(A=rng.normal(size=(3, 3)), X=rng.normal(size=(3, 3)),
                a=rng.normal(size=3), b=rng.normal(size=3), x=rng.normal(size=3))


def rel(u, v):
    return np.linalg.norm(u - v) / max(np.linalg.norm(v), 1e-12)


def test_01_a_dot_x(data):
    a, x = data["a"], data["x"]
    assert rel(grad_a_dot_x(a, x), numerical_gradient(lambda t: float(a @ t), x)) < TOL


def test_02_Ax_is_transpose(data):
    A, x = data["A"], data["x"]
    g = grad_Ax(A, x)
    assert g.shape == (3, 3)
    assert rel(g, numerical_jacobian(lambda t: A @ t, x)) < TOL
    A2 = np.arange(6, dtype=float).reshape(2, 3)          # không vuông: A (2x3), x (3,) -> grad 3x2
    assert grad_Ax(A2, np.zeros(3)).shape == (3, 2)


def test_03_quadratic_form_nonsymmetric(data):
    A, x = data["A"], data["x"]                            # A KHÔNG đối xứng
    g = grad_quadratic_form(A, x)
    assert rel(g, numerical_gradient(lambda t: float(t @ A @ t), x)) < TOL
    assert not np.allclose(g, 2 * A @ x)                   # (A+A^T)x khác 2Ax khi A không đối xứng


def test_04_sq_residual(data):
    A, b, x = data["A"], data["b"], data["x"]
    g = grad_sq_residual(A, x, b)
    assert rel(g, numerical_gradient(lambda t: float(np.sum((A @ t - b) ** 2)), x)) < TOL


def test_05_trace_AX(data):
    A, X = data["A"], data["X"]
    assert rel(grad_trace_AX(A, X), numerical_gradient(lambda T: float(np.trace(A @ T)), X)) < TOL


def test_06_trace_XtAX(data):
    A, X = data["A"], data["X"]
    assert rel(grad_trace_XtAX(A, X), numerical_gradient(lambda T: float(np.trace(T.T @ A @ T)), X)) < TOL


def test_07_aXb(data):
    a, X, b = data["a"], data["X"], data["b"]
    assert rel(grad_aXb(a, X, b), numerical_gradient(lambda T: float(a @ T @ b), X)) < TOL


def test_08_frobenius(data):
    X = data["X"]
    assert rel(grad_frobenius_sq(X), numerical_gradient(lambda T: float(np.sum(T * T)), X)) < TOL
    assert np.allclose(grad_frobenius_sq(X), 2 * X)


def test_09_det(data):
    X = data["X"]
    g = grad_det(X)
    assert rel(g, numerical_gradient(lambda T: float(np.linalg.det(T)), X)) < TOL
    assert np.allclose(g, np.linalg.det(X) * np.linalg.inv(X).T, atol=1e-10)   # det(X) X^{-T}


def test_det_singular_matrix_still_defined():
    X = np.array([[1.0, 2.0], [2.0, 4.0]])                 # suy biến: det = 0, X^{-1} không tồn tại
    assert np.allclose(grad_det(X), [[4.0, -2.0], [-2.0, 1.0]])   # ma trận phần phụ đại số
    assert np.allclose(cofactor_matrix(np.array([[5.0]])), [[1.0]])  # 1x1


def test_det_hand_value_3x3():
    X = np.array([[1.0, 2.0, -1.0], [1.0, 2.0, 1.0], [2.0, 3.0, 0.0]])   # det = 2 (đề Chương 1)
    C = cofactor_matrix(X)
    assert np.isclose(float(np.sum(X[0] * C[0])), 2.0)     # khai triển Laplace theo hàng 1


@pytest.mark.parametrize("call", [
    lambda: grad_a_dot_x(np.ones(3), np.ones(4)),
    lambda: grad_Ax(np.ones((2, 3)), np.ones(4)),
    lambda: grad_quadratic_form(np.ones((3, 3)), np.ones(2)),
    lambda: grad_quadratic_form(np.ones((2, 3)), np.ones(3)),
    lambda: grad_sq_residual(np.ones((3, 3)), np.ones(3), np.ones(2)),
    lambda: grad_aXb(np.ones(2), np.ones((3, 3)), np.ones(3)),
    lambda: grad_det(np.ones((2, 3))),
])
def test_shape_errors(call):
    with pytest.raises(ValueError):
        call()


def test_inputs_not_mutated(data):
    A, X = data["A"], data["X"]
    A0, X0 = A.copy(), X.copy()
    grad_trace_XtAX(A, X); grad_det(X); grad_frobenius_sq(X)
    assert np.array_equal(A, A0) and np.array_equal(X, X0)
