"""Bài 1 + Bài 3 (phần đạo hàm số). Oracle: tính tay + SymPy. Viết TRƯỚC khi có mã (Bước 2)."""
import numpy as np
import pytest
import sympy as sp

from ch3calc import numerical_gradient, numerical_hessian, numerical_jacobian
from ch3calc.examples import f1, grad_f1, hess_f1


def test_bai1_gradient_hand_value():
    # Oracle tính tay: tại (1,2,3) grad = (6, 11, 4)
    g = numerical_gradient(f1, np.array([1.0, 2.0, 3.0]))
    assert np.allclose(g, [6.0, 11.0, 4.0], atol=1e-6)


def test_bai1_hessian_hand_value():
    H = numerical_hessian(f1, np.array([1.0, 2.0, 3.0]))
    expected = np.array([[2, 2, 0], [2, 6, -1], [0, -1, 2]], dtype=float)
    assert np.allclose(H, expected, atol=1e-5)
    assert np.allclose(H, H.T, atol=0)          # đối xứng do cách tính


def test_bai1_vs_sympy():
    x1, x2, x3 = sp.symbols("x1 x2 x3")
    f = x1**2 + 2*x1*x2 + 3*x2**2 - x2*x3 + x3**2
    X = (x1, x2, x3)
    grad = sp.lambdify(X, [sp.diff(f, v) for v in X])
    hess = sp.lambdify(X, sp.hessian(f, X).tolist())
    pt = np.array([0.3, -1.2, 2.5])
    assert np.allclose(grad_f1(pt), grad(*pt), atol=1e-12)
    assert np.allclose(hess_f1(pt), np.array(hess(*pt), dtype=float), atol=1e-12)
    assert np.allclose(numerical_gradient(f1, pt), grad(*pt), atol=1e-6)


def test_bai1_lecture_vd7_regression():
    # Đề mẫu bài giảng VD7: f = x1^2 - 2 x1 x2 + 2 x2^2, tại (1,2): grad = (-2, 6)
    f = lambda x: x[0]**2 - 2*x[0]*x[1] + 2*x[1]**2
    assert np.allclose(numerical_gradient(f, np.array([1.0, 2.0])), [-2.0, 6.0], atol=1e-6)
    assert np.allclose(numerical_hessian(f, np.array([1.0, 2.0])), [[2, -2], [-2, 4]], atol=1e-5)


def test_central_beats_forward_on_smooth_function():
    f = lambda x: float(np.sum(np.exp(x) * np.sin(x)))
    x = np.array([0.3, -0.7, 1.1])
    exact = np.exp(x) * (np.sin(x) + np.cos(x))
    err_c = np.linalg.norm(numerical_gradient(f, x, 1e-5, "central") - exact)
    err_f = np.linalg.norm(numerical_gradient(f, x, 1e-5, "forward") - exact)
    assert err_c < 1e-8 < err_f


# ---- ca biên ----
def test_n_equals_one():
    assert np.allclose(numerical_gradient(lambda x: x[0]**2, np.array([3.0])), [6.0], atol=1e-6)


def test_x_contains_zero():
    g = numerical_gradient(lambda x: np.sin(x[0]) + x[1]**2, np.array([0.0, 0.0]))
    assert np.allclose(g, [1.0, 0.0], atol=1e-6)


def test_f_returns_int():
    g = numerical_gradient(lambda x: 3, np.array([1.0, 2.0]))
    assert np.allclose(g, [0.0, 0.0])


def test_does_not_mutate_input():
    x = np.array([1.0, 2.0, 3.0]); before = x.copy()
    numerical_gradient(f1, x); numerical_hessian(f1, x)
    assert np.array_equal(x, before)


def test_f_that_mutates_its_argument_does_not_corrupt_result():
    def bad_f(x):
        v = float(x[0]**2 + x[1]**2); x[:] = 0.0; return v   # cố ý sửa đối số
    g = numerical_gradient(bad_f, np.array([1.0, 2.0]))
    assert np.allclose(g, [2.0, 4.0], atol=1e-6)


@pytest.mark.parametrize("bad_delta", [0.0, -1e-5, float("nan"), float("inf")])
def test_bad_delta_raises(bad_delta):
    with pytest.raises(ValueError):
        numerical_gradient(f1, np.array([1.0, 2.0, 3.0]), delta=bad_delta)


def test_bad_method_and_empty_and_scalar_raise():
    with pytest.raises(ValueError):
        numerical_gradient(f1, np.array([1.0, 2.0, 3.0]), method="backward")
    with pytest.raises(ValueError):
        numerical_gradient(f1, np.array([]))
    with pytest.raises(ValueError):
        numerical_gradient(f1, np.float64(2.0))


def test_matrix_variable_gradient_shape():
    X = np.arange(6, dtype=float).reshape(2, 3)
    g = numerical_gradient(lambda M: float(np.sum(M * M)), X)
    assert g.shape == X.shape and np.allclose(g, 2 * X, atol=1e-6)


def test_jacobian_layout_is_n_by_m():
    # f: R^3 -> R^2, f = (x0*x1, x1+x2). Quy ước lớp: cột j = gradient của f_j (n x m)
    f = lambda x: np.array([x[0] * x[1], x[1] + x[2]])
    J = numerical_jacobian(f, np.array([2.0, 3.0, 5.0]))
    assert J.shape == (3, 2)
    assert np.allclose(J, [[3.0, 0.0], [2.0, 1.0], [0.0, 1.0]], atol=1e-6)


def test_hessian_random_quadratic_vs_closed_form():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)); x = rng.normal(size=4)
    f = lambda t: float(t @ A @ t)
    assert np.allclose(numerical_hessian(f, x), A + A.T, atol=1e-5)
