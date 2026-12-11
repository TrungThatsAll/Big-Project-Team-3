"""Regression tests: scale, conditioning, and independent mathematical oracles."""
import numpy as np
import pytest
from src import ch1

ATOL = 1e-8
RTOL = 1e-6


@pytest.mark.parametrize('scale', [1e-7, 1e-14, 1e8])
@pytest.mark.parametrize('name', ['determinant_gauss', 'determinant_laplace'])
def test_scaled_determinant(name, scale):
    a = scale * np.array([[2., 1.], [1., 2.]])
    # Zero absolute tolerance avoids accepting an incorrect zero determinant.
    np.testing.assert_allclose(getattr(ch1, name)(a), 3 * scale**2,
                               rtol=RTOL, atol=0)


@pytest.mark.parametrize('scale', [1e-7, 1e-14, 1e8])
def test_scaled_rank(scale):
    a = scale * np.array([[2., 1.], [1., 2.]])
    assert ch1.rank_gauss(a) == np.linalg.matrix_rank(a) == 2


@pytest.mark.parametrize('scale', [1e-7, 1e-14, 1e8])
@pytest.mark.parametrize('name', ['inverse_gauss_jordan', 'inverse_adjugate'])
def test_scaled_inverse(name, scale):
    a = scale * np.array([[2., 1.], [1., 2.]])
    inv = getattr(ch1, name)(a)
    np.testing.assert_allclose(inv, np.linalg.inv(a), atol=0, rtol=RTOL)
    np.testing.assert_allclose(a @ inv, np.eye(2), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize('scale', [1e-14, 1e8])
def test_scaled_solve(scale):
    a = scale * np.array([[2., 1.], [1., 2.]])
    b = scale * np.array([4., 5.])
    np.testing.assert_allclose(ch1.solve_linear_system(a, b), [1., 2.],
                               atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize('eps', [1e-3, 1e-5, 1e-7])
def test_near_singular(eps):
    a = np.array([[1., 1.], [1., 1. + eps]])
    assert ch1.rank_gauss(a) == np.linalg.matrix_rank(a)
    for fn in (ch1.inverse_gauss_jordan, ch1.inverse_adjugate):
        inv = fn(a)
        np.testing.assert_allclose(inv, np.linalg.inv(a), atol=ATOL, rtol=RTOL)
        np.testing.assert_allclose(a @ inv, np.eye(2), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize('name', ['inverse_gauss_jordan', 'inverse_adjugate'])
def test_scaled_singular(name):
    with pytest.raises(ValueError):
        getattr(ch1, name)(1e-14 * np.array([[1., 2.], [2., 4.]]))


def test_determinant_product():
    rng = np.random.default_rng(2026)
    a, b = rng.normal(size=(2, 4, 4))
    expected = np.linalg.det(a) * np.linalg.det(b)
    for fn in (ch1.determinant_laplace, ch1.determinant_gauss):
        np.testing.assert_allclose(fn(a @ b), expected, atol=ATOL, rtol=RTOL)


def test_lecture_examples():
    a = np.array([[1., 2., -1.], [1., 2., 1.], [2., 3., 0.]])
    for fn in (ch1.determinant_gauss, ch1.determinant_laplace):
        assert fn(a) == pytest.approx(2.)
    for fn in (ch1.inverse_gauss_jordan, ch1.inverse_adjugate):
        np.testing.assert_allclose(fn(a), np.linalg.inv(a), atol=ATOL, rtol=RTOL)
    d = [[1, 2, 1, 3, 4], [2, 4, 0, 2, 2], [3, 6, 1, 5, 6]]
    assert ch1.rank_gauss(d) == np.linalg.matrix_rank(d) == 2


@pytest.mark.parametrize('m', [-2., 2., 3., 7.])
def test_parameter_examples(m):
    a = [[m, 1, 0], [2, 1, 1], [0, 0, 2]]
    b = [[m, 1, 0, 0], [3, 1, 1, 0], [0, 0, 2, 1], [0, 0, 0, 3]]
    assert ch1.determinant_gauss(a) == pytest.approx(2*(m-2), abs=ATOL)
    assert ch1.determinant_gauss(b) == pytest.approx(6*(m-3), abs=ATOL)
    assert ch1.rank_gauss(b) == np.linalg.matrix_rank(b)
    if m == 3:
        with pytest.raises(ValueError):
            ch1.inverse_gauss_jordan(b)
    else:
        np.testing.assert_allclose(ch1.inverse_gauss_jordan(b), np.linalg.inv(b), atol=ATOL, rtol=RTOL)


def test_equation_example():
    a = np.array([[1., 2.], [3., 4.]])
    b = np.array([[2., 0.], [1., 2.]])
    x = ch1.add(a, ch1.multiply(b, ch1.inverse_gauss_jordan(ch1.transpose(a))))
    np.testing.assert_allclose((x-a) @ a.T, b, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(x, a + b @ np.linalg.inv(a.T), atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(ch1.matrix_power(np.diag([2., -3.]), 4), np.diag([16., 81.]))


def test_ml_example():
    x, y = np.arange(4.), np.array([1., 3., 4., 6.])
    w, pred, mse = ch1.linear_regression_normal_equation(x, y)
    expected = np.linalg.lstsq(np.column_stack((np.ones(4), x)), y, rcond=None)[0]
    np.testing.assert_allclose(w, expected, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(w, [1.1, 1.6], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(pred, [1.1, 2.7, 4.3, 5.9], atol=ATOL, rtol=RTOL)
    assert mse == pytest.approx(.05)


@pytest.mark.parametrize('name', ['determinant_gauss', 'rank_gauss', 'inverse_gauss_jordan', 'inverse_adjugate', 'is_symmetric'])
def test_invalid_tolerance(name):
    for tol in (-1., np.nan, np.inf):
        with pytest.raises(ValueError):
            getattr(ch1, name)(np.eye(2), tol)


@pytest.mark.parametrize('name', ['transpose', 'conjugate_transpose', 'is_hermitian', 'rank_gauss', 'inverse_gauss_jordan'])
def test_nonfinite(name):
    with pytest.raises(ValueError):
        getattr(ch1, name)([[np.nan]])


def test_no_forbidden_operations_in_source():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(ch1))
    forbidden = {'dot', 'matmul', 'det', 'inv', 'matrix_rank', 'solve', 'lstsq', 'linalg'}
    for node in ast.walk(tree):
        assert not isinstance(node, ast.MatMult)
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert not any(alias.name.startswith('scipy') for alias in node.names)
