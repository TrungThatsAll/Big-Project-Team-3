"""Kiểm thử Chương 6: khoảng tin cậy (Bài 6.1), MLE/MAP (Bài 6.2).

Oracle độc lập: tính tay, tính chất xác suất và thư viện chuẩn (chỉ trong test).
"""

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta, t

from ch6_bernoulli_map import bernoulli_credible_interval, bernoulli_map
from ch6_confidence_interval import (
    confidence_interval_mean,
    sample_mean_and_unbiased_var,
    simulate_ci_coverage,
)
from ch6_mle_map import GaussianGenerativeClassifier, MAPRidgeRegression
from ch6_poisson_mle import (
    poisson_fisher_information,
    poisson_mle,
    poisson_wald_ci,
)

ROOT = Path(__file__).resolve().parents[1] / "src"

# ---------------------------------------------------------------------------
# Bài 6.1 – Đặc trưng mẫu & khoảng tin cậy
# ---------------------------------------------------------------------------


def test_sample_moments_manual_oracle() -> None:
    """Oracle tính tay: x=[1,2,3,4] → X̄=2.5, S'²=5/3."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean_val, var_val = sample_mean_and_unbiased_var(x)
    assert mean_val == pytest.approx(2.5)
    assert var_val == pytest.approx(5.0 / 3.0)


def test_sample_variance_matches_numpy_oracle() -> None:
    """Oracle thư viện: S'² = np.var(ddof=1) (seed cố định)."""
    x = np.random.default_rng(3).normal(size=50)
    assert sample_mean_and_unbiased_var(x)[1] == pytest.approx(
        np.var(x, ddof=1)
    )


def test_sample_moments_n2() -> None:
    """Biên: n=2 là mẫu nhỏ nhất, S'² = (x₁-x₂)²/2."""
    mean_val, var_val = sample_mean_and_unbiased_var(np.array([1.0, 3.0]))
    assert mean_val == pytest.approx(2.0)
    assert var_val == pytest.approx(2.0)


def test_coverage_n100_is_tight() -> None:
    """Seed cố định: n=100 cho độ phủ sát mức danh nghĩa hơn n nhỏ."""
    coverage = simulate_ci_coverage(
        true_mu=0.0, true_sigma=1.0, n=100, M=500, confidence=0.95, seed=7
    )
    assert 0.92 <= coverage <= 0.98


def test_confidence_interval_matches_scipy_oracle() -> None:
    """Oracle thư viện: CI khớp scipy.stats.t.interval."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean_val, var_val = sample_mean_and_unbiased_var(x)
    expected = t.interval(
        0.95, len(x) - 1, loc=mean_val, scale=np.sqrt(var_val / len(x))
    )
    assert confidence_interval_mean(x, 0.95) == pytest.approx(expected)


def test_confidence_interval_rejects_bad_input() -> None:
    """Biên: confidence ngoài (0,1), mảng 2D, n<2, NaN."""
    x = np.array([1.0, 2.0, 3.0])
    for bad in (0.0, 1.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            confidence_interval_mean(x, bad)
    with pytest.raises(ValueError):
        confidence_interval_mean(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        confidence_interval_mean(np.array([1.0]))
    with pytest.raises(ValueError, match="NaN"):
        confidence_interval_mean(np.array([1.0, np.nan]))


def test_coverage_is_reproducible_and_near_nominal() -> None:
    """Seed cố định: độ phủ gần 0.95 và lặp lại cho cùng kết quả."""
    first = simulate_ci_coverage(
        true_mu=10.0, true_sigma=3.0, n=40, M=2000, confidence=0.95, seed=123
    )
    second = simulate_ci_coverage(
        true_mu=10.0, true_sigma=3.0, n=40, M=2000, confidence=0.95, seed=123
    )
    assert first == second
    assert 0.93 <= first <= 0.97


def test_coverage_rejects_bad_parameters() -> None:
    """Biên: n<2, M<1, sigma<=0 bị từ chối."""
    with pytest.raises(ValueError):
        simulate_ci_coverage(n=1)
    with pytest.raises(ValueError):
        simulate_ci_coverage(M=0)
    with pytest.raises(ValueError):
        simulate_ci_coverage(true_sigma=0.0)


def test_estimation_does_not_mutate_input() -> None:
    """Bất biến: mảng mẫu không bị thay đổi."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    backup = x.copy()
    sample_mean_and_unbiased_var(x)
    confidence_interval_mean(x)
    assert np.array_equal(x, backup)


# ---------------------------------------------------------------------------
# Bài 6.2A – Gaussian Generative Classifier
# ---------------------------------------------------------------------------


@pytest.fixture()
def binary_data() -> tuple[np.ndarray, np.ndarray]:
    """Hai lớp 1D tách rời, mỗi lớp có phương sai nội lớp 0.25."""
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    y = np.array([0, 0, 1, 1])
    return X, y


def test_gaussian_classifier_manual_mle(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Oracle tính tay: π̂=0.5, μ̂₀=0.5, μ̂₁=10.5, Σ̂=0.25."""
    X, y = binary_data
    clf = GaussianGenerativeClassifier().fit(X, y)
    assert np.allclose(clf.classes_, [0, 1])
    assert clf.priors_[0] == pytest.approx(0.5)
    assert clf.priors_[1] == pytest.approx(0.5)
    assert clf.means_[0] == pytest.approx([0.5])
    assert clf.means_[1] == pytest.approx([10.5])
    assert clf.cov_ == pytest.approx(np.array([[0.25]]))


def test_gaussian_classifier_predictions_and_probabilities(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Oracle xác suất: dự đoán đúng, mỗi hàng tổng 1, p(x=0|C₀) > 0.99."""
    X, y = binary_data
    clf = GaussianGenerativeClassifier().fit(X, y)
    probs = clf.predict_proba(X)
    assert probs.shape == (4, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 0] > 0.99
    assert np.array_equal(clf.predict(X), y)


def test_gaussian_classifier_keeps_string_labels(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Biên: nhãn chuỗi được giữ nguyên, không bị ép về int."""
    X, _ = binary_data
    y = np.array(["a", "a", "b", "b"])
    clf = GaussianGenerativeClassifier().fit(X, y)
    assert np.array_equal(clf.classes_, np.array(["a", "b"]))
    assert np.array_equal(clf.predict(X), y)


def test_gaussian_classifier_refit_resets_state(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Biên: refit không giữ lớp cũ trong priors_/means_."""
    X, y = binary_data
    clf = GaussianGenerativeClassifier().fit(X, y)
    clf.fit(X, np.full(4, 7))
    assert np.array_equal(clf.classes_, [7])
    assert set(clf.priors_) == {7}
    assert set(clf.means_) == {7}


def test_gaussian_classifier_singular_covariance(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Biên: hiệp phương sai suy biến vẫn phân loại được nhờ pseudo-inverse."""
    _, y = binary_data
    X = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0], [11.0, 11.0]])
    clf = GaussianGenerativeClassifier().fit(X, y)
    assert np.array_equal(clf.predict(X), y)


def test_gaussian_classifier_validation(
    binary_data: tuple[np.ndarray, np.ndarray],
) -> None:
    """Biên: sai shape, NaN, predict trước fit, sai số chiều."""
    X, y = binary_data
    with pytest.raises(ValueError):
        GaussianGenerativeClassifier().fit(X, np.array([0, 0, 1]))
    with pytest.raises(ValueError, match="NaN"):
        GaussianGenerativeClassifier().fit(np.array([[np.nan], [1.0]]), [0, 1])
    with pytest.raises(RuntimeError):
        GaussianGenerativeClassifier().predict(X)
    clf = GaussianGenerativeClassifier().fit(X, y)
    with pytest.raises(ValueError):
        clf.predict_proba(np.zeros((2, 2)))


# ---------------------------------------------------------------------------
# Bài 6.2B – MAP Ridge Regression
# ---------------------------------------------------------------------------


def test_ridge_matches_solve_oracle() -> None:
    """Oracle thư viện: ŵ khớp np.linalg.solve(XᵀX+αI, Xᵀy)."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    alpha = 2.5
    expected = np.linalg.solve(
        X.T @ X + alpha * np.eye(4), X.T @ y
    )
    model = MAPRidgeRegression(alpha=alpha).fit(X, y)
    assert np.allclose(model.coef_, expected, atol=1e-10)
    assert np.allclose(model.predict(X), X @ expected, atol=1e-10)


def test_ridge_large_alpha_shrinks_weights() -> None:
    """Bất biến toán học: α lớn kéo ‖w‖ về 0."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    small = MAPRidgeRegression(alpha=0.01).fit(X, y)
    large = MAPRidgeRegression(alpha=1e6).fit(X, y)
    assert np.linalg.norm(large.coef_) < np.linalg.norm(small.coef_)


def test_ridge_rejects_invalid_alpha() -> None:
    """Biên: alpha âm hoặc không hữu hạn bị từ chối."""
    with pytest.raises(ValueError):
        MAPRidgeRegression(alpha=-1.0)
    with pytest.raises(ValueError):
        MAPRidgeRegression(alpha=np.inf)


def test_ridge_alpha_zero_singular_raises() -> None:
    """Biên: α=0 và XᵀX suy biến phải ném ValueError."""
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    with pytest.raises(ValueError, match="suy biến"):
        MAPRidgeRegression(alpha=0.0).fit(X, np.array([1.0, 2.0, 3.0]))


def test_ridge_predict_validation() -> None:
    """Biên: predict trước fit, sai số chiều, y 2D."""
    with pytest.raises(RuntimeError):
        MAPRidgeRegression().predict(np.zeros((2, 2)))
    model = MAPRidgeRegression().fit(np.eye(2), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        MAPRidgeRegression().fit(np.eye(2), np.zeros((2, 1)))


def test_ridge_does_not_mutate_input() -> None:
    """Bất biến: X và y không bị thay đổi."""
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([1.0, 2.0, 3.0])
    X_backup, y_backup = X.copy(), y.copy()
    model = MAPRidgeRegression(alpha=0.5).fit(X, y)
    model.predict(X)
    assert np.array_equal(X, X_backup)
    assert np.array_equal(y, y_backup)


# ---------------------------------------------------------------------------
# Bài 6.3 – MLE Poisson
# ---------------------------------------------------------------------------


def test_poisson_mle_manual_oracle() -> None:
    """Oracle tính tay: x=[0..4] → λ̂=2; I(2)=n/λ=2.5."""
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert poisson_mle(x) == pytest.approx(2.0)
    assert poisson_fisher_information(2.0, 5) == pytest.approx(2.5)


def test_poisson_mle_matches_numpy_oracle() -> None:
    """Oracle thư viện: λ̂ = np.mean (seed cố định)."""
    x = np.random.default_rng(21).poisson(4.0, size=200).astype(float)
    assert poisson_mle(x) == pytest.approx(np.mean(x))


def test_poisson_wald_ci_matches_formula_oracle() -> None:
    """Oracle công thức: λ̂ ± 1.95996·√(λ̂/n)."""
    x = np.array([2.0, 3.0, 4.0, 5.0, 6.0])
    lam = poisson_mle(x)
    se = np.sqrt(lam / x.size)
    z = 1.959963984540054
    assert poisson_wald_ci(x, 0.95) == pytest.approx((lam - z * se, lam + z * se))


def test_poisson_rejects_bad_samples() -> None:
    """Biên: đếm âm/không nguyên, n<2, NaN, λ̂=0, confidence sai."""
    with pytest.raises(ValueError):
        poisson_mle(np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        poisson_mle(np.array([1.5, 2.0]))
    with pytest.raises(ValueError):
        poisson_mle(np.array([1.0]))
    with pytest.raises(ValueError, match="NaN"):
        poisson_mle(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        poisson_wald_ci(np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        poisson_wald_ci(np.array([1.0, 2.0]), confidence=1.2)
    with pytest.raises(ValueError):
        poisson_fisher_information(0.0, 10)
    with pytest.raises(ValueError):
        poisson_fisher_information(2.0, 0)


def test_poisson_does_not_mutate_input() -> None:
    """Bất biến: mẫu đếm không bị thay đổi."""
    x = np.array([1.0, 2.0, 3.0])
    backup = x.copy()
    poisson_mle(x)
    poisson_wald_ci(x)
    assert np.array_equal(x, backup)


# ---------------------------------------------------------------------------
# Bài 6.4 – MAP Bernoulli + Beta prior
# ---------------------------------------------------------------------------


def test_bernoulli_map_manual_oracle() -> None:
    """Oracle tính tay: y=[1,1,0], α=β=1 → α'=3, β'=2, mean=0.6, MAP=2/3."""
    y = np.array([1.0, 1.0, 0.0])
    res = bernoulli_map(y, alpha=1.0, beta=1.0)
    assert res["alpha_post"] == pytest.approx(3.0)
    assert res["beta_post"] == pytest.approx(2.0)
    assert res["posterior_mean"] == pytest.approx(0.6)
    assert res["map"] == pytest.approx(2.0 / 3.0)


def test_bernoulli_credible_interval_matches_beta_oracle() -> None:
    """Oracle thư viện: credible interval khớp scipy.stats.beta.interval."""
    y = np.array([1.0, 0.0, 1.0, 1.0])
    lo, hi = bernoulli_credible_interval(y, alpha=2.0, beta=3.0, confidence=0.9)
    expected = beta.interval(0.9, 2.0 + 3, 3.0 + 1)
    assert (lo, hi) == pytest.approx(expected)


def test_bernoulli_map_boundary_modes() -> None:
    """Biên: mode nằm ở biên 0/1 khi một tham số hậu nghiệm ≤ 1."""
    assert bernoulli_map(np.ones(4), alpha=1.0, beta=1.0)["map"] == pytest.approx(1.0)
    assert bernoulli_map(np.zeros(4), alpha=1.0, beta=1.0)["map"] == pytest.approx(0.0)


def test_bernoulli_validation() -> None:
    """Biên: nhãn không nhị phân, rỗng, α/β≤0, confidence sai, NaN."""
    with pytest.raises(ValueError):
        bernoulli_map(np.array([0.0, 2.0]))
    with pytest.raises(ValueError):
        bernoulli_map(np.array([]))
    with pytest.raises(ValueError):
        bernoulli_map(np.array([0.0, 1.0]), alpha=0.0)
    with pytest.raises(ValueError):
        bernoulli_map(np.array([0.0, 1.0]), beta=-1.0)
    with pytest.raises(ValueError):
        bernoulli_credible_interval(np.array([0.0, 1.0]), confidence=0.0)
    with pytest.raises(ValueError, match="NaN"):
        bernoulli_map(np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        bernoulli_map(np.array([[0.0, 1.0]]))


def test_bernoulli_does_not_mutate_input() -> None:
    """Bất biến: mảng nhãn không bị thay đổi."""
    y = np.array([0.0, 1.0, 1.0])
    backup = y.copy()
    bernoulli_map(y)
    bernoulli_credible_interval(y)
    assert np.array_equal(y, backup)


# ---------------------------------------------------------------------------
# RULES: không dùng hàm giải sẵn trong source Chương 6
# ---------------------------------------------------------------------------

BANNED_CHAINS = (
    "np.var",
    "np.cov",
    "np.polyfit",
    "np.linalg.lstsq",
    "t.interval",
    "norm.fit",
)
BANNED_PREFIXES = ("sklearn.", "scipy.stats.t.interval", "scipy.stats.norm.fit")


def _attribute_chain(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _ch6_source_files() -> list[Path]:
    """Mọi file nguồn ch6_*.py (bỏ file test)."""
    return sorted(
        path for path in ROOT.glob("ch6_*.py") if not path.name.startswith("test_")
    )


def test_no_banned_solver_calls_in_ch6_source() -> None:
    """AST: mọi source ch6_*.py không gọi các hàm bị RULES cấm."""
    for path in _ch6_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        chains = [
            _attribute_chain(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
        ]
        offenders = [
            chain
            for chain in chains
            if chain in BANNED_CHAINS or chain.startswith(BANNED_PREFIXES)
        ]
        assert not offenders, f"{path.name} dùng hàm bị cấm: {offenders}"
