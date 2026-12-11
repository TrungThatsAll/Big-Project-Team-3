"""Bài 3 (khảo sát sai số theo delta): hàm KHÔNG bậc hai f(x) = sum(e^x sin x)."""
import numpy as np

from ch3calc import error_vs_delta

F = lambda x: float(np.sum(np.exp(x) * np.sin(x)))
G = lambda x: np.exp(x) * (np.sin(x) + np.cos(x))
X = np.random.default_rng(1).normal(size=3)
DELTAS = 10.0 ** np.arange(-12, 0)


def _best(method):
    errs = error_vs_delta(F, G, X, DELTAS, method)
    return DELTAS[int(np.argmin(errs))], errs


def test_central_best_delta_near_1e_minus_5():
    best, errs = _best("central")
    assert 1e-6 <= best <= 1e-4
    assert errs.min() < 1e-9


def test_forward_best_delta_near_1e_minus_8():
    best, errs = _best("forward")
    assert 1e-9 <= best <= 1e-7
    assert 1e-9 < errs.min() < 1e-7


def test_truncation_branch_slopes_1_and_2():
    for method, slope in (("forward", 1.0), ("central", 2.0)):
        errs = error_vs_delta(F, G, X, DELTAS, method)
        mask = DELTAS >= 1e-4                           # nhánh sai số cắt cụt (δ lớn)
        s = np.polyfit(np.log10(DELTAS[mask]), np.log10(errs[mask]), 1)[0]
        assert abs(s - slope) < 0.2


def test_roundoff_branch_error_grows_when_delta_tiny():
    for method in ("forward", "central"):
        errs = error_vs_delta(F, G, X, DELTAS, method)
        assert errs[0] > 100 * errs.min()               # δ=1e-12 tệ hơn đáy ít nhất 100 lần


def test_quadratic_function_central_is_exact_for_all_delta():
    A = np.random.default_rng(1).normal(size=(3, 3))
    fq = lambda t: float(t @ A @ t)
    gq = lambda t: (A + A.T) @ t
    errs = error_vs_delta(fq, gq, X, np.array([1e-1, 1e-3, 1e-5]), "central")
    assert np.all(errs < 1e-9)                         # không có đáy chữ V với hàm bậc hai
