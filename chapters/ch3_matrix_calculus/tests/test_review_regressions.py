"""Oracle hồi quy bổ sung trước khi sửa ngày 13/12/2026.

Không dùng output từ hàm đang kiểm làm expected. Giữ nguyên bộ test cũ.
"""
import math
import numpy as np
import pytest
import sympy as sp
import ch3calc as c
from ch3calc import examples as ex
from ch3calc.analysis_tools import _norm2


@pytest.mark.parametrize('x', [[1., 2.], [-2., 0.], [0., 0.], [1., -1.], np.random.default_rng(13).normal(size=2)])
def test_jacobian_shared_callback_buffer(x):
    # Oracle: f=(x^2+y, xy), gradient layout n x m.
    buf = np.empty(2)
    def f(p):
        buf[:] = [p[0]**2+p[1], p[0]*p[1]]
        return buf
    a, b = x
    np.testing.assert_allclose(c.numerical_jacobian(f, x), [[2*a, b], [1., a]], atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize('name,n', [(name, 3 if name in ('f1','grad_f1','hess_f1','f2a','grad_f2a','g2a','grad_g2a') else 2)
    for name in ('f1','grad_f1','hess_f1','f2a','grad_f2a','g2a','grad_g2a','f2b','grad_f2b','g2b','grad_g2b','f5','grad_f5','hess_f5')])
@pytest.mark.parametrize('bad', ['wrong_shape', 'nonfinite'])
def test_example_contract(name, n, bad):
    # Hợp đồng: các hàm ví dụ cố định số chiều, chỉ nhận dữ liệu thực hữu hạn.
    p = np.zeros(n+1) if bad == 'wrong_shape' else np.full(n, np.nan)
    with pytest.raises(ValueError):
        getattr(ex, name)(p)


@pytest.mark.parametrize('fn', [c.numerical_gradient, c.numerical_hessian, c.numerical_jacobian])
@pytest.mark.parametrize('delta', [[1e-4], 'bad', 1+2j])
def test_delta_must_be_real_scalar(fn, delta):
    f = (lambda x: np.array([x[0]**2])) if fn is c.numerical_jacobian else (lambda x: x[0]**2)
    with pytest.raises(ValueError):
        fn(f, [1.], delta=delta)


@pytest.mark.parametrize('fn', [c.ridge_loss, c.ridge_grad, c.ridge_hessian, c.ridge_solve])
@pytest.mark.parametrize('lam', [[.2], 'bad', 1+2j])
def test_ridge_lambda_must_be_real_scalar(fn, lam):
    X, y, w = [[1.]], [2.], [1.]
    args = (X, lam) if fn is c.ridge_hessian else (X, y, lam) if fn is c.ridge_solve else (X, y, w, lam)
    with pytest.raises(ValueError):
        fn(*args)


@pytest.mark.parametrize('fn', [c.ridge_loss, c.ridge_grad])
def test_ridge_missing_w(fn):
    with pytest.raises(ValueError):
        fn([[1.]], [2.], None, .1)


@pytest.mark.parametrize('tol', [[1e-10], 'bad', 1+2j])
def test_pd_tol_must_be_real_scalar(tol):
    with pytest.raises(ValueError):
        c.is_positive_definite([[1.]], tol=tol)


@pytest.mark.parametrize('scale', [1e-200, 1e200])
def test_norm_avoids_square_underflow_overflow(scale):
    v = np.array([3*scale, 4*scale])
    assert _norm2(v) == pytest.approx(math.hypot(*v), rel=1e-14, abs=0)


@pytest.mark.parametrize('scale', [1e-200, 1e200])
def test_error_vs_delta_linear_scaled(scale):
    # Đạo hàm của f(t)=scale*t là scale; không lấy expected từ numerical_gradient.
    f = lambda p: scale*p[0]
    g = lambda p: np.array([scale])
    result = c.error_vs_delta(f, g, np.array([0.]), np.array([.5, .25]))
    np.testing.assert_allclose(result, [0., 0.], atol=1e-14)


@pytest.mark.parametrize('small', [1e-13, 1e-16])
def test_det_small_nonzero_minor(small):
    # Định thức khác bài toán giải hệ: không được tự ý làm tròn minor khác 0.
    A = np.diag([1., small])
    assert c.det_gauss(A) == pytest.approx(small, rel=1e-14, abs=0)


@pytest.mark.parametrize('small', [1e-13, 1e-16])
def test_cofactor_small_nonzero_minor(small):
    # det diag(1,1,s) = s, gradient cofactor = diag(s,s,1).
    # SymPy dùng số hữu tỉ chính xác để xác nhận oracle.
    M = sp.diag(1, 1, sp.Rational(str(small)))
    expected = np.array(M.cofactor_matrix(), dtype=float)
    np.testing.assert_allclose(c.cofactor_matrix(np.array(M, dtype=float)), expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(c.grad_det(np.array(M, dtype=float)), expected, rtol=1e-14, atol=0)
