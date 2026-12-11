import numpy as np
import pytest
from src.ch1 import (
    transpose, conjugate_transpose, add, multiply, matrix_power, is_square,
    is_upper_triangular, is_lower_triangular, is_diagonal, is_symmetric,
    is_hermitian, is_row_echelon, determinant_laplace, determinant_gauss,
    rank_gauss, inverse_gauss_jordan, cofactor_matrix, inverse_adjugate,
    solve_linear_system, linear_regression_normal_equation,
)


def test_matrix_operations_hand_oracle_and_numpy_oracle():
    A = np.array([[1., 2.], [3., 4.]])
    B = np.array([[2., 0.], [1., 2.]])
    np.testing.assert_allclose(add(A, B), [[3, 2], [4, 6]])
    np.testing.assert_allclose(multiply(A, B), [[4, 4], [10, 8]])
    np.testing.assert_allclose(transpose(A), [[1, 3], [2, 4]])
    np.testing.assert_allclose(matrix_power(A, 2), [[7, 10], [15, 22]])
    np.testing.assert_allclose(multiply(A, B), np.matmul(A, B), atol=1e-8, rtol=1e-6)


def test_complex_conjugate_transpose():
    A = np.array([[1+2j, 3-1j]])
    np.testing.assert_allclose(conjugate_transpose(A), [[1-2j], [3+1j]])


def test_classifiers():
    assert is_square([[1, 0], [0, 1]])
    assert is_upper_triangular([[1, 2], [0, 3]])
    assert is_lower_triangular([[1, 0], [2, 3]])
    assert is_diagonal([[2, 0], [0, 4]])
    assert is_symmetric([[1, 2], [2, 1]])
    assert is_hermitian([[2, 1+2j], [1-2j, 3]])
    assert is_row_echelon([[1, 2, 0], [0, 0, 1], [0, 0, 0]])
    assert not is_row_echelon([[0, 1], [1, 0]])


def test_determinants_against_hand_and_numpy():
    A = np.array([[2., 1., 0.], [1., 2., 1.], [0., 1., 2.]])
    assert determinant_laplace(A) == pytest.approx(4.0)
    assert determinant_gauss(A) == pytest.approx(4.0)
    rng = np.random.default_rng(42)
    for _ in range(5):
        M = rng.normal(size=(4, 4))
        assert determinant_gauss(M) == pytest.approx(float(np.linalg.det(M)), abs=1e-8, rel=1e-6)


def test_determinant_requires_square_and_pivot_swap():
    with pytest.raises(ValueError): determinant_gauss([[1, 2, 3], [4, 5, 6]])
    assert determinant_gauss([[0., 1.], [2., 3.]]) == pytest.approx(-2.0)
    assert determinant_laplace([[7.]]) == pytest.approx(7.0)


def test_rank_rectangular_and_oracle():
    A = np.array([[1., 2., 1., 3.], [2., 4., 0., 2.], [3., 6., 1., 5.]])
    assert rank_gauss(A) == 2
    assert rank_gauss(A) == np.linalg.matrix_rank(A)
    assert rank_gauss([[0., 1.], [0., 2.]]) == 1


def test_inverse_gauss_jordan_and_adjugate():
    A = np.array([[2., 1., 0.], [1., 2., 1.], [0., 1., 2.]])
    expected = 0.25 * np.array([[3., -2., 1.], [-2., 4., -2.], [1., -2., 3.]])
    inv = inverse_gauss_jordan(A)
    np.testing.assert_allclose(inv, expected, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(inverse_adjugate(A), expected, atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(A @ inv, np.eye(3), atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(inv, np.linalg.inv(A), atol=1e-8, rtol=1e-6)


def test_inverse_edge_cases():
    with pytest.raises(ValueError): inverse_gauss_jordan([[1., 2.], [2., 4.]])
    with pytest.raises(ValueError): inverse_adjugate([[1., 2.], [2., 4.]])
    with pytest.raises(ValueError): inverse_gauss_jordan([[1., 2., 3.]])
    np.testing.assert_allclose(inverse_gauss_jordan([[0., 1.], [2., 3.]]), [[-1.5, .5], [1., 0.]])


def test_cofactor_and_solve():
    A = np.array([[2., 1.], [1., 1.]])
    np.testing.assert_allclose(cofactor_matrix(A), [[1., -1.], [-1., 2.]])
    b = np.array([5., 3.])
    x = solve_linear_system(A, b)
    np.testing.assert_allclose(x, [2., 1.])
    np.testing.assert_allclose(A @ x, b)
    with pytest.raises(ValueError): solve_linear_system([[1., 2.], [2., 4.]], b)


def test_power_and_input_validation():
    A = np.array([[1., 2.], [3., 4.]])
    original = A.copy()
    np.testing.assert_allclose(matrix_power(A, 0), np.eye(2))
    np.testing.assert_array_equal(A, original)
    with pytest.raises(ValueError): matrix_power([[1., 2.]], 2)
    with pytest.raises(ValueError): matrix_power(A, -1)
    with pytest.raises(ValueError): add([[1, 2]], [[1], [2]])
    with pytest.raises(ValueError): multiply([[1, 2]], [[1, 2]])


def test_regression_oracle_and_edge_case():
    x = np.array([0., 1., 2.]); y = np.array([1., 3., 5.])
    w, y_hat, mse = linear_regression_normal_equation(x, y)
    np.testing.assert_allclose(w, [1., 2.], atol=1e-8)
    np.testing.assert_allclose(y_hat, y, atol=1e-8)
    assert mse == pytest.approx(0.0, abs=1e-12)
    X = np.column_stack((np.ones_like(x), x))
    np.testing.assert_allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-8)
    with pytest.raises(ValueError): linear_regression_normal_equation([1, 2], [1])
