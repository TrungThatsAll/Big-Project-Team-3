"""Bài 2: quy tắc tích và quy tắc chuỗi (quy ước lớp: grad f là ma trận n x m)."""
import numpy as np
import pytest
import sympy as sp

from ch3calc import chain_rule, numerical_jacobian, product_rule
from ch3calc import examples as ex


def test_2a_chain_rule_hand_value():
    # Tính tay tại (1,2,3): [[2,0],[1,3],[1,8]]
    x = np.array([1.0, 2.0, 3.0])
    got = chain_rule(ex.grad_f2a(x), ex.grad_g2a(ex.f2a(x)))
    assert got.shape == (3, 2)
    assert np.allclose(got, [[2, 0], [1, 3], [1, 8]], atol=1e-12)


def test_2a_chain_rule_vs_numeric_random_points():
    rng = np.random.default_rng(7)
    for _ in range(5):
        x = rng.normal(size=3)
        got = chain_rule(ex.grad_f2a(x), ex.grad_g2a(ex.f2a(x)))
        num = numerical_jacobian(lambda t: ex.g2a(ex.f2a(t)), x)
        assert np.allclose(got, num, atol=1e-6)


def test_2a_vs_sympy():
    x, y, z = sp.symbols("x y z")
    comp = sp.Matrix([x*y + z, (y + z) * z])
    sym = np.array(comp.jacobian([x, y, z]).T.subs({x: 0.4, y: -1.3, z: 2.0}).tolist(), dtype=float)
    p = np.array([0.4, -1.3, 2.0])
    assert np.allclose(chain_rule(ex.grad_f2a(p), ex.grad_g2a(ex.f2a(p))), sym, atol=1e-12)


def test_chain_rule_is_not_commutative():
    x = np.array([1.0, 2.0, 3.0])
    gf, gg = ex.grad_f2a(x), ex.grad_g2a(ex.f2a(x))     # 3x3 và 3x2
    with pytest.raises(ValueError):
        chain_rule(gg, gf)                              # đảo thứ tự: 3x2 @ 3x3 không hợp lệ


def test_2b_product_rule_hand_value():
    # Tính tay tại (1,2): (12, 6)
    x = np.array([1.0, 2.0])
    got = product_rule(ex.grad_f2b(x), ex.grad_g2b(x), ex.f2b(x), ex.g2b(x))
    assert np.allclose(got, [12.0, 6.0], atol=1e-12)


def test_2b_product_rule_vs_numeric():
    from ch3calc import numerical_gradient
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = rng.normal(size=2)
        got = product_rule(ex.grad_f2b(x), ex.grad_g2b(x), ex.f2b(x), ex.g2b(x))
        num = numerical_gradient(lambda t: float(ex.f2b(t) @ ex.g2b(t)), x)
        assert np.allclose(got, num, atol=1e-6)


def test_lecture_vd11_regression():
    # Bài giảng VD11: f=(y,z,x), g=(x+z, y-z)  =>  grad(g∘f) = [[1,-1],[1,0],[0,1]]
    gf = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    gg = np.array([[1, 0], [0, 1], [1, -1]], dtype=float)
    assert np.allclose(chain_rule(gf, gg), [[1, -1], [1, 0], [0, 1]])


def test_lecture_vd10_regression():
    # Bài giảng VD10: f=(x,x+y,y), g=(x,x-y,y); f^T g = 2x^2 => grad = (4x, 0)
    x = np.array([2.0, 5.0])
    gf = np.array([[1, 1, 0], [0, 1, 1]], dtype=float)
    gg = np.array([[1, 1, 0], [0, -1, 1]], dtype=float)
    f = np.array([x[0], x[0] + x[1], x[1]]); g = np.array([x[0], x[0] - x[1], x[1]])
    assert np.allclose(product_rule(gf, gg, f, g), [8.0, 0.0])


def test_shape_errors():
    with pytest.raises(ValueError):
        product_rule(np.ones((2, 3)), np.ones((2, 2)), np.ones(3), np.ones(2))
    with pytest.raises(ValueError):
        chain_rule(np.ones(3), np.ones((3, 2)))          # không phải ma trận 2 chiều
