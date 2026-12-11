"""Bài 5: Taylor bậc 1, 2 của f(x,y) = e^x cos y tại (0,0)."""
import numpy as np
import pytest

from ch3calc import convergence_order, taylor1, taylor2
from ch3calc.examples import f5, grad_f5, hess_f5

C = np.array([0.0, 0.0])


def test_taylor_closed_forms():
    t1, t2 = taylor1(f5, grad_f5, C), taylor2(f5, grad_f5, hess_f5, C)
    p = np.array([0.3, -0.4])
    assert np.isclose(t1(p), 1 + 0.3)                                    # T1 = 1 + x
    assert np.isclose(t2(p), 1 + 0.3 + (0.3**2 - 0.4**2) / 2)           # T2 = 1 + x + (x^2-y^2)/2


def test_exact_at_center_and_for_zero_step():
    t1, t2 = taylor1(f5, grad_f5, C), taylor2(f5, grad_f5, hess_f5, C)
    assert t1(C) == f5(C) == t2(C)


def test_hand_error_table():
    direction = np.array([0.6, 0.8])
    t1, t2 = taylor1(f5, grad_f5, C), taylor2(f5, grad_f5, hess_f5, C)
    expected = {0.4: (3.33e-2, 1.09e-2), 0.2: (6.90e-3, 1.30e-3), 0.1: (1.56e-3, 1.60e-4), 0.05: (3.70e-4, 1.97e-5)}
    for r, (e1, e2) in expected.items():
        p = r * direction
        assert abs(abs(f5(p) - t1(p)) - e1) / e1 < 0.01
        assert abs(abs(f5(p) - t2(p)) - e2) / e2 < 0.01


def test_convergence_orders_are_2_and_3():
    direction = np.array([0.6, 0.8])
    radii = np.array([0.2, 0.1, 0.05, 0.025])
    t1, t2 = taylor1(f5, grad_f5, C), taylor2(f5, grad_f5, hess_f5, C)
    e1 = np.array([abs(f5(r * direction) - t1(r * direction)) for r in radii])
    e2 = np.array([abs(f5(r * direction) - t2(r * direction)) for r in radii])
    assert abs(convergence_order(radii, e1) - 2.0) < 0.3
    assert abs(convergence_order(radii, e2) - 3.0) < 0.3


def test_linear_function_taylor1_is_exact():
    f = lambda x: 3 * x[0] - 2 * x[1] + 5
    t1 = taylor1(f, lambda x: np.array([3.0, -2.0]), np.array([1.0, 1.0]))
    p = np.array([-4.0, 7.0])
    assert np.isclose(t1(p), f(p))


def test_numeric_hessian_gives_same_accuracy():
    from ch3calc import numerical_gradient, numerical_hessian
    t2n = taylor2(f5, lambda x: numerical_gradient(f5, x), lambda x: numerical_hessian(f5, x), C)
    t2 = taylor2(f5, grad_f5, hess_f5, C)
    p = np.array([0.06, 0.08])
    assert abs(t2n(p) - t2(p)) < 1e-8


def test_shape_error_and_convergence_order_validation():
    t1 = taylor1(f5, grad_f5, C)
    with pytest.raises(ValueError):
        t1(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        convergence_order(np.array([0.1]), np.array([1e-3]))             # cần ≥ 2 điểm
    with pytest.raises(ValueError):
        convergence_order(np.array([0.1, 0.05]), np.array([1e-3, 0.0]))  # sai số 0 không lấy log
