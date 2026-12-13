"""Cross-chapter contracts checked against the uploaded TEAM3 repository.

Standalone chapter distributions intentionally skip these tests when the shared
files are absent. In the team tree a missing or broken import is a real failure.
"""
from pathlib import Path
import sys
import numpy as np
import pytest
import ch3calc as c

ROOT = Path(__file__).resolve().parents[3]
if not (ROOT / 'mathml.py').is_file():
    pytest.skip('Cần repo nhóm có mathml.py để chạy tích hợp', allow_module_level=True)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mathml import check_quadratic_convexity, closest_point_on_convex_polygon
from chapters.ch1_linear_algebra.src.ch1 import determinant_gauss, solve_linear_system


@pytest.mark.parametrize('X,y,lam', [
    ([[1., 0.], [1., 1.], [1., 2.]], [1., 2., 4.], .5),
    ([[2.]], [3.], .25),
    ([[1., 1.], [2., 2.]], [2., 4.], .1),
    (np.random.default_rng(33).normal(size=(6,3)), np.arange(6.), .2),
])
def test_ridge_hessian_and_chapter1_solver(X, y, lam):
    X, y = np.array(X), np.array(y)
    # H=2(X^T X + lambda I); RHS=-gradient at zero / 2.
    H = c.ridge_hessian(X, lam)
    rhs = -c.ridge_grad(X, y, np.zeros(X.shape[1]), lam) / 2
    expected_H = 2 * (X.T @ X + lam * np.eye(X.shape[1]))
    np.testing.assert_allclose(H, expected_H, atol=1e-8, rtol=1e-6)
    expected_w = np.linalg.solve(expected_H / 2, X.T @ y)
    np.testing.assert_allclose(solve_linear_system(H / 2, rhs), expected_w, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(c.ridge_solve(X, y, lam), expected_w, atol=1e-8, rtol=1e-6)
    strict, minors = check_quadratic_convexity(H)
    assert strict and c.is_positive_definite(H)
    np.testing.assert_allclose(minors, [np.linalg.det(H[:k,:k]) for k in range(1,H.shape[0]+1)], atol=1e-8, rtol=1e-6)
    assert determinant_gauss(H) == pytest.approx(np.linalg.det(H), rel=1e-6, abs=1e-8)


@pytest.mark.parametrize('point,expected', [([2., .5], [1., .5]), ([-1., -1.], [0., 0.]), ([.25, .75], [.25,.75]), ([1., .5], [1.,.5])])
def test_ch5_polygon_projection_and_ch3_derivatives(point, expected):
    # The objective in mathml.closest_point_on_convex_polygon is ||x-a||²/2.
    a = np.array(point); expected = np.array(expected)
    vertices = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    m, d = closest_point_on_convex_polygon(a, vertices)
    np.testing.assert_allclose(m, expected, atol=1e-8, rtol=1e-6)
    assert d == pytest.approx(np.linalg.norm(expected-a), abs=1e-8, rel=1e-6)
    objective = lambda x: float(np.sum((x-a)**2)/2)
    np.testing.assert_allclose(c.numerical_gradient(objective,m), m-a, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(c.numerical_hessian(objective,m), np.eye(2), atol=1e-8, rtol=1e-6)
