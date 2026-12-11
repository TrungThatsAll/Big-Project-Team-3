"""Independent oracles for the 20 existing Chapter 1 public functions.

Each function has two normal, two edge and one seeded random case.
Reference library calls are deliberately confined to this test module.
"""
import numpy as np
import pytest
from src import ch1

ATOL = 1e-8
RTOL = 1e-6
RNG = np.random.default_rng(42)
R = RNG.integers(-4, 5, size=(3, 3)).astype(float)
S = RNG.integers(-4, 5, size=(3, 2)).astype(float)
T = RNG.integers(-4, 5, size=(2, 3)).astype(float)
H = R.T @ R + 5 * np.eye(3)
A = np.array([[2., 1.], [1., 1.]])
B = np.array([[1., 3.], [2., 4.]])
P = np.array([[0., 1.], [2., 3.]])
Z = np.zeros((2, 2))
D = np.diag([2., -3., 4.])
SING = np.array([[1., 2.], [2., 4.]])
C = np.array([[2., 1+2j], [1-2j, 3.]])


def cofactor_oracle(a):
    """Independent minor determinants, including the 0x0 minor."""
    a = np.asarray(a, dtype=float)
    return np.array([[(-1)**(i+j) * np.linalg.det(
        np.delete(np.delete(a, i, axis=0), j, axis=1))
        for j in range(len(a))] for i in range(len(a))])


def echelon_oracle(a, tol=1e-10):
    """Definition: first nonzero column of each row, zero rows last."""
    a = np.asarray(a)
    pivots = [next(iter(np.flatnonzero(np.abs(row) > tol)), a.shape[1])
              for row in a]
    active = [p for p in pivots if p != a.shape[1]]
    return (pivots == active + [a.shape[1]] * (len(pivots)-len(active))
            and all(i < j for i, j in zip(active, active[1:])))


def regression_oracle(x, y):
    X = np.column_stack((np.ones(len(x)), x))
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    pred = X @ w
    return w, pred, float(np.mean((np.asarray(y)-pred)**2))


# Each row: name, case category, arguments, expected value or exception.
CASES = []


def register(name, cases):
    for category, (args, expected) in zip(
            ('normal-1', 'normal-2', 'edge-1', 'edge-2', 'random-seed42'), cases):
        CASES.append(pytest.param(name, args, expected, id=f'{name}-{category}'))


register('transpose', [((A,), A.T), ((S,), S.T),
                       (([[7.]],), [[7.]]), (([1, 2],), ValueError), ((R,), R.T)])
register('conjugate_transpose', [((C,), C.conj().T), ((S,), S.T),
    (([[2+3j]],), [[2-3j]]), (([1, 2],), ValueError), ((R+1j*R.T,), (R+1j*R.T).conj().T)])
register('add', [((A,B), A+B), ((S,S), S+S), (([[0.]],[[3.]]), [[3.]]),
                 ((A,S), ValueError), ((R,H), R+H)])
register('multiply', [((A,B), A@B), ((S,T), S@T), (([[0.]],[[7.]]), [[0.]]),
                      ((A,S), ValueError), ((R,H), R@H)])
register('matrix_power', [((A,3), np.linalg.matrix_power(A,3)), ((P,2), P@P),
                          ((A,0), np.eye(2)), ((A,-1), ValueError), ((R,4), np.linalg.matrix_power(R,4))])
register('is_square', [((A,), True), ((S,), False), (([[1]],), True), (([1,2],), ValueError), ((R,), R.shape[0]==R.shape[1])])
register('is_upper_triangular', [(([[1,2],[0,3]],), True), ((B,), False), ((Z,), True), ((S,), False), ((R,), bool(np.allclose(R,np.triu(R),atol=1e-10,rtol=0)))])
register('is_lower_triangular', [(([[1,0],[2,3]],), True), ((B,), False), ((Z,), True), ((S,), False), ((R,), bool(np.allclose(R,np.tril(R),atol=1e-10,rtol=0)))])
register('is_diagonal', [((D,), True), ((B,), False), (([[0]],), True), ((S,), False), ((R,), bool(np.allclose(R,np.diag(np.diag(R)),atol=1e-10,rtol=0)))])
register('is_symmetric', [((A,), True), ((B,), False), (([[0]],), True), ((S,), False), ((H,), bool(np.allclose(H,H.T,atol=1e-10,rtol=0)))])
register('is_hermitian', [((C,), True), ((B,), False), (([[1j]],), False), ((S,), False), ((H+1j*(R-R.T),), bool(np.allclose(H+1j*(R-R.T),(H+1j*(R-R.T)).conj().T,atol=1e-10,rtol=0)))])
register('is_row_echelon', [(([[1,2,3],[0,1,2]],), True), (([[0,1],[1,0]],), False), ((Z,), True), (([[0,0],[0,1]],), False), ((np.triu(R),), echelon_oracle(np.triu(R)))])
for name in ('determinant_laplace','determinant_gauss'):
    register(name, [((A,), np.linalg.det(A)), ((P,), -2.), (([[7.]],), 7.), ((SING,), 0.), ((R,), np.linalg.det(R))])
register('rank_gauss', [((A,), 2), ((S,), int(np.linalg.matrix_rank(S))), ((Z,), 0), ((SING,), 1), ((R,), int(np.linalg.matrix_rank(R)))])
for name in ('inverse_gauss_jordan','inverse_adjugate'):
    register(name, [((A,), np.linalg.inv(A)), ((P,), np.linalg.inv(P)), (([[4.]],), [[.25]]), ((SING,), ValueError), ((H,), np.linalg.inv(H))])
register('cofactor_matrix', [((A,), [[1,-1],[-1,2]]), ((B,), cofactor_oracle(B)), (([[7.]],), [[1.]]), ((S,), ValueError), ((R,), cofactor_oracle(R))])
register('solve_linear_system', [((A,[5.,3.]), [2.,1.]), ((P,[[1.],[5.]]), np.linalg.solve(P,[[1.],[5.]])), (([[4.]],[8.]), [2.]), ((SING,[1.,2.]), ValueError), ((H,R[0]), np.linalg.solve(H,R[0]))])
x = np.arange(7.,dtype=float)
y = 1.5+2*x+RNG.normal(size=len(x))
register('linear_regression_normal_equation', [(([0.,1.,2.],[1.,3.,5.]), ([1.,2.],[1.,3.,5.],0.)), (([1.,2.,4.],[2.,5.,7.]),regression_oracle([1.,2.,4.],[2.,5.,7.])), (([0.,1.],[3.,2.]), ([3.,-1.],[3.,2.],0.)), (([1.,1.],[2.,3.]),ValueError), ((x,y),regression_oracle(x,y))])


@pytest.mark.parametrize('name,args,expected', CASES)
def test_independent_oracle(name, args, expected):
    # Work on independent copies and verify that the original inputs survive.
    inputs = tuple(a.copy() if isinstance(a,np.ndarray) else a for a in args)
    snapshots = [a.copy() if isinstance(a,np.ndarray) else None for a in inputs]
    fn = getattr(ch1,name)
    if expected is ValueError:
        with pytest.raises(ValueError):
            fn(*inputs)
    else:
        actual = fn(*inputs)
        if name == 'linear_regression_normal_equation':
            for value, target in zip(actual,expected):
                np.testing.assert_allclose(value,target,atol=ATOL,rtol=RTOL)
        elif isinstance(expected, (bool, np.bool_)):
            assert actual == expected
        else:
            np.testing.assert_allclose(actual,expected,atol=ATOL,rtol=RTOL)
    for actual, saved in zip(inputs,snapshots):
        if saved is not None:
            np.testing.assert_array_equal(actual,saved)


@pytest.mark.parametrize('name,args', [
    ('multiply',(A,S)), ('multiply',(A, np.ones((3,1)))),
    ('determinant_laplace',(S,)), ('determinant_gauss',(S,)),
    ('inverse_adjugate',(S,)), ('inverse_gauss_jordan',(S,)),
    ('solve_linear_system',(A,[1.])),
    ('linear_regression_normal_equation',([1.,2.],[3.])),
])
def test_additional_invalid_inputs(name,args):
    # A 2x2 times 3x2 is invalid; all entries here are incompatible shapes.
    with pytest.raises(ValueError):
        getattr(ch1,name)(*args)
