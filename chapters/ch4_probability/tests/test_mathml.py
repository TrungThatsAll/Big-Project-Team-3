"""Unit tests chuẩn pytest cho mathml.py (Chương 4: Tổ hợp và Xác suất).

Đối chiếu 100% với các Oracle độc lập (tính tay, tính chất toán học,
math.comb/perm, scipy.stats, np.mean/cov, sklearn.naive_bayes.CategoricalNB)
và toàn bộ trường hợp biên bắt buộc trong spec.md.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from sklearn.naive_bayes import CategoricalNB

from chapters.ch4_probability.src import mathml
from chapters.ch4_probability.src.mathml import (
    CategoricalNaiveBayes,
    bayes_theorem,
    binomial_pmf,
    chebyshev_bound,
    cholesky,
    discrete_1d_stats,
    discrete_2d_analysis,
    estimate_mvn_params,
    exponential_cdf,
    exponential_pdf,
    hypergeom_pmf,
    log_comb,
    markov_bound,
    min_variance_portfolio,
    monte_carlo_bayes,
    normal_cdf,
    normal_pdf,
    poisson_pmf,
    safe_comb,
    safe_perm,
    sample_exponential_inv,
    sample_mvn,
    sample_uniform_inv,
    uniform_cdf,
    uniform_pdf,
)


# ============================================================================
# BÀI 1: TỔ HỢP AN TOÀN SỐ HỌC, XÁC SUẤT ĐẦY ĐỦ, BAYES & MONTE CARLO
# ============================================================================


def test_comb_perm_oracle_and_large_n() -> None:
    """Đối chiếu C(10,3)=120, P(10,3)=720, math.comb/perm và n=1000 không tràn số."""
    assert safe_comb(10, 3) == 120
    assert safe_perm(10, 3) == 720
    assert safe_comb(1000, 500) == math.comb(1000, 500)
    assert safe_perm(100, 20) == math.perm(100, 20)
    assert np.isclose(
        log_comb(1000, 500),
        math.log(math.comb(1000, 500)),
        rtol=1e-6,
        atol=1e-8,
    )


def test_binomial_and_hypergeom_oracle() -> None:
    """Đối chiếu binomial_pmf và hypergeom_pmf với tính tay và scipy.stats."""
    # Tính tay: n=4, k=2, p=0.5 -> 0.375
    assert np.isclose(binomial_pmf(4, 2, 0.5), 0.375, rtol=1e-6, atol=1e-8)

    # Đề mẫu Bernoulli trắc nghiệm: n=10, p=0.25, k=2
    assert np.isclose(
        binomial_pmf(10, 2, 0.25),
        float(stats.binom.pmf(2, 10, 0.25)),
        rtol=1e-6,
        atol=1e-8,
    )

    # Biên n lớn không tràn số: n=1000, k=500, p=0.5
    assert np.isclose(
        binomial_pmf(1000, 500, 0.5),
        float(stats.binom.pmf(500, 1000, 0.5)),
        rtol=1e-6,
        atol=1e-8,
    )

    # Biên p=0 và p=1 không gây ln(0)
    assert binomial_pmf(10, 0, 0.0) == 1.0
    assert binomial_pmf(10, 3, 0.0) == 0.0
    assert binomial_pmf(10, 10, 1.0) == 1.0
    assert binomial_pmf(10, 4, 1.0) == 0.0

    # Siêu bội đối chiếu scipy.stats.hypergeom.pmf
    for k in range(0, 6):
        assert np.isclose(
            hypergeom_pmf(20, 7, 5, k),
            float(stats.hypergeom.pmf(k, 20, 7, 5)),
            rtol=1e-6,
            atol=1e-8,
        )
    # Trường hợp k > K vẫn trả về 0.0
    assert hypergeom_pmf(10, 2, 5, 4) == 0.0


def test_comb_binomial_edge_errors() -> None:
    """Biên k < 0 hoặc k > n hoặc p ngoài [0, 1] phải ném ValueError."""
    with pytest.raises(ValueError):
        log_comb(5, -1)
    with pytest.raises(ValueError):
        safe_comb(5, 6)
    with pytest.raises(ValueError):
        safe_perm(5, 6)
    with pytest.raises(ValueError):
        binomial_pmf(5, -1, 0.5)
    with pytest.raises(ValueError):
        binomial_pmf(5, 6, 0.5)
    with pytest.raises(ValueError):
        binomial_pmf(5, 2, 1.2)
    with pytest.raises(ValueError):
        hypergeom_pmf(10, 4, 5, 6)


def test_bayes_3_workshops_and_monte_carlo() -> None:
    """Oracle Bài 1: 3 phân xưởng và kiểm chứng Monte Carlo N=10^6 sai số < 1e-3."""
    priors = np.array([0.3, 0.5, 0.2])
    likelihoods = np.array([0.02, 0.03, 0.05])
    priors_orig = priors.copy()
    lik_orig = likelihoods.copy()

    p_b, post = bayes_theorem(priors, likelihoods)
    expected_post = np.array([6.0 / 31.0, 15.0 / 31.0, 10.0 / 31.0])

    assert np.isclose(p_b, 0.031, rtol=1e-6, atol=1e-8)
    assert np.allclose(post, expected_post, rtol=1e-6, atol=1e-8)
    assert int(np.argmax(post)) == 1  # Phân xưởng 2 cao nhất
    assert np.array_equal(priors, priors_orig)
    assert np.array_equal(likelihoods, lik_orig)

    # Monte Carlo tại N = 1_000_000 (seed=42)
    p_b_mc, post_mc = monte_carlo_bayes(priors, likelihoods, n_samples=1_000_000, seed=42)
    assert abs(p_b_mc - p_b) < 1e-3
    assert np.max(np.abs(post_mc - expected_post)) < 1e-2


def test_bayes_4_machines_custom_and_edges() -> None:
    """Đề tự đặt 4 máy sản xuất và các trường hợp biên Bayes."""
    priors = np.array([0.2, 0.3, 0.35, 0.15])
    lik = np.array([0.01, 0.02, 0.04, 0.05])
    p_b, post = bayes_theorem(priors, lik)
    assert np.isclose(p_b, 0.0295, rtol=1e-6, atol=1e-8)
    assert np.allclose(post, np.array([20, 60, 140, 75]) / 295.0, rtol=1e-6, atol=1e-8)

    # Biên lỗi
    with pytest.raises(ValueError):
        bayes_theorem(np.array([-0.1, 1.1]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        bayes_theorem(np.array([0.3, 0.3]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        bayes_theorem(np.array([0.5, 0.5]), np.array([0.5]))
    with pytest.raises(ValueError):
        bayes_theorem(np.array([0.5, 0.5]), np.array([0.0, 0.0]))


# ============================================================================
# BÀI 2: PHÂN PHỐI, SINH MẪU, BẤT ĐẲNG THỨC & VECTOR NGẪU NHIÊN 1D-2D
# ============================================================================


def test_distributions_vs_scipy_oracle() -> None:
    """Đối chiếu Poisson, Chuẩn, Đều, Mũ (vô hướng & mảng) với scipy.stats."""
    # Poisson
    k_vals = np.array([0, 1, 2, 5, 10])
    assert np.isclose(poisson_pmf(3, 2.5), float(stats.poisson.pmf(3, 2.5)), rtol=1e-6, atol=1e-8)
    assert np.allclose(poisson_pmf(k_vals, 3.2), stats.poisson.pmf(k_vals, 3.2), rtol=1e-6, atol=1e-8)

    # Normal N(0, 1) và N(2.0, 1.5^2)
    assert np.isclose(normal_pdf(0.0, 0.0, 1.0), 1.0 / math.sqrt(2.0 * math.pi), rtol=1e-6, atol=1e-8)
    assert np.isclose(normal_cdf(0.0, 0.0, 1.0), 0.5, rtol=1e-6, atol=1e-8)
    x_grid = np.array([-3.0, -1.0, 0.0, 2.0, 4.5])
    assert np.allclose(normal_pdf(x_grid, 2.0, 1.5), stats.norm.pdf(x_grid, loc=2.0, scale=1.5), rtol=1e-6, atol=1e-8)
    assert np.allclose(normal_cdf(x_grid, 2.0, 1.5), stats.norm.cdf(x_grid, loc=2.0, scale=1.5), rtol=1e-6, atol=1e-8)

    # Uniform U(-1, 3)
    u_grid = np.array([-2.0, -1.0, 0.5, 3.0, 5.0])
    assert np.allclose(uniform_pdf(u_grid, -1.0, 3.0), stats.uniform.pdf(u_grid, loc=-1.0, scale=4.0), rtol=1e-6, atol=1e-8)
    assert np.allclose(uniform_cdf(u_grid, -1.0, 3.0), stats.uniform.cdf(u_grid, loc=-1.0, scale=4.0), rtol=1e-6, atol=1e-8)

    # Exponential Exp(lam=2.0)
    e_grid = np.array([-1.0, 0.0, 0.5, 2.0])
    assert np.allclose(exponential_pdf(e_grid, 2.0), stats.expon.pdf(e_grid, scale=0.5), rtol=1e-6, atol=1e-8)
    assert np.allclose(exponential_cdf(e_grid, 2.0), stats.expon.cdf(e_grid, scale=0.5), rtol=1e-6, atol=1e-8)


def test_inverse_sampling_and_inequalities() -> None:
    """Kiểm tra sinh mẫu biến đổi ngược (seed=42) và bất đẳng thức Markov/Chebyshev."""
    u_samples = sample_uniform_inv(2.0, 5.0, size=50_000, seed=42)
    assert u_samples.shape == (50_000,)
    assert np.all((u_samples >= 2.0) & (u_samples <= 5.0))
    assert abs(float(np.mean(u_samples)) - 3.5) < 2e-2

    e_samples = sample_exponential_inv(lam=2.0, size=50_000, seed=42)
    assert e_samples.shape == (50_000,)
    assert np.all(e_samples >= 0.0)
    assert abs(float(np.mean(e_samples)) - 0.5) < 1e-2
    assert abs(float(np.var(e_samples)) - 0.25) < 2e-2

    # Markov & Chebyshev
    assert np.isclose(markov_bound(2.0, 5.0), 0.4, rtol=1e-6, atol=1e-8)
    assert np.isclose(chebyshev_bound(4.0, 4.0), 0.25, rtol=1e-6, atol=1e-8)

    # Biên lỗi phân phối & bất đẳng thức
    with pytest.raises(ValueError):
        poisson_pmf(2, 0.0)
    with pytest.raises(ValueError):
        normal_pdf(0.0, 0.0, -1.0)
    with pytest.raises(ValueError):
        uniform_pdf(0.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        exponential_pdf(1.0, -0.5)
    with pytest.raises(ValueError):
        markov_bound(-1.0, 2.0)
    with pytest.raises(ValueError):
        chebyshev_bound(1.0, 0.0)


def test_discrete_1d_stats_investment_and_large_shift() -> None:
    """Đề mẫu đầu tư 1D và kiểm tra ổn định số học với dữ liệu 10^9 + {1, 2, 3}."""
    p = np.array([0.2, 0.6, 0.2])
    s_a = discrete_1d_stats(np.array([5.0, 10.0, 15.0]), p)
    s_b = discrete_1d_stats(np.array([0.0, 10.0, 20.0]), p)
    assert np.isclose(s_a["mean"], 10.0, atol=1e-8)
    assert np.isclose(s_a["var"], 10.0, atol=1e-8)
    assert np.isclose(s_b["mean"], 10.0, atol=1e-8)
    assert np.isclose(s_b["var"], 40.0, atol=1e-8)
    assert s_a["var"] < s_b["var"]
    assert s_a["mode"] == 10.0 and s_a["median"] == 10.0

    # Ổn định số học công thức 2 lượt trên dữ liệu 10^9 + {1, 2, 3}
    big_x = np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0])
    probs_eq = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    s_big = discrete_1d_stats(big_x, probs_eq)
    assert np.isclose(s_big["var"], 2.0 / 3.0, rtol=1e-6, atol=1e-8)


def test_discrete_2d_analysis_portfolio_and_counterexample() -> None:
    """Oracle Bài 2 (cổ phiếu-trái phiếu 2D), ví dụ ngược Cov=0 và biến hằng."""
    x = np.array([0.0, 2.0])
    y = np.array([0.0, 2.0])
    joint = np.array([[0.4, 0.1], [0.1, 0.4]])
    joint_orig = joint.copy()

    res = discrete_2d_analysis(x, y, joint)
    assert np.allclose(res["p_x"], [0.5, 0.5], atol=1e-8)
    assert np.allclose(res["p_y"], [0.5, 0.5], atol=1e-8)
    assert np.isclose(res["mean_x"], 1.0, atol=1e-8)
    assert np.isclose(res["var_x"], 1.0, atol=1e-8)
    assert np.isclose(res["cov"], 0.6, atol=1e-8)
    assert np.isclose(res["corr"], 0.6, atol=1e-8)
    assert np.allclose(res["cond_exp_y_given_x"], [0.4, 1.6], atol=1e-8)
    assert np.isclose(res["law_total_exp"], res["mean_y"], atol=1e-8)
    assert np.array_equal(joint, joint_orig)

    # Danh mục phương sai tối thiểu
    s_star, min_var, exp_ret = min_variance_portfolio(x, y, joint)
    assert np.isclose(s_star, 0.5, atol=1e-8)
    assert np.isclose(min_var, 0.8, atol=1e-8)
    assert np.isclose(exp_ret, 1.0, atol=1e-8)

    # Ví dụ ngược phản biện: X in {-1, 0, 1} đều, Y = X^2 => Cov = 0 nhưng không độc lập
    x_ce = np.array([-1.0, 0.0, 1.0])
    y_ce = np.array([0.0, 1.0])
    j_ce = np.array([[0.0, 1.0 / 3.0], [1.0 / 3.0, 0.0], [0.0, 1.0 / 3.0]])
    res_ce = discrete_2d_analysis(x_ce, y_ce, j_ce)
    assert np.isclose(res_ce["cov"], 0.0, atol=1e-8)
    assert not np.isclose(j_ce[1, 1], res_ce["p_x"][1] * res_ce["p_y"][1], atol=1e-8)

    # Biến hằng (D[X] = 0) phải ném ValueError khi tính tương quan
    with pytest.raises(ValueError):
        discrete_2d_analysis(
            np.array([5.0]),
            np.array([0.0, 1.0]),
            np.array([[0.5, 0.5]]),
        )


# ============================================================================
# BÀI 3: CHUẨN NHIỀU CHIỀU (CHOLESKY) & CATEGORICAL NAIVE BAYES
# ============================================================================


def test_cholesky_and_mvn_oracle_and_edges() -> None:
    """Oracle Bài 3: Cholesky, sinh 100.000 mẫu MVN, ước lượng tham số so với np.mean/cov."""
    mu = np.array([1.0, -2.0])
    cov = np.array([[2.0, 0.8], [0.8, 1.0]])
    mu_orig, cov_orig = mu.copy(), cov.copy()

    L = cholesky(cov)
    assert np.allclose(L @ L.T, cov, rtol=1e-6, atol=1e-8)

    samples = sample_mvn(mu, cov, n_samples=100_000, seed=42)
    assert samples.shape == (100_000, 2)
    assert np.array_equal(mu, mu_orig)
    assert np.array_equal(cov, cov_orig)

    mu_hat, cov_hat = estimate_mvn_params(samples)
    assert np.max(np.abs(mu_hat - mu)) < 2e-2
    assert np.max(np.abs(cov_hat - cov)) < 5e-2

    # Đối chiếu estimate_mvn_params trực tiếp với np.mean và np.cov(..., rowvar=False)
    assert np.allclose(mu_hat, np.mean(samples, axis=0), atol=1e-10)
    assert np.allclose(cov_hat, np.cov(samples, rowvar=False), atol=1e-10)

    # Biên lỗi: cov không đối xứng, không xác định dương, N <= 1
    with pytest.raises(ValueError):
        sample_mvn(mu, np.array([[2.0, 0.9], [0.1, 1.0]]), n_samples=10)
    with pytest.raises(ValueError):
        sample_mvn(mu, np.array([[1.0, 2.0], [2.0, 1.0]]), n_samples=10)
    with pytest.raises(ValueError):
        estimate_mvn_params(np.array([[1.0, 2.0]]))


def test_categorical_naive_bayes_oracle_and_sklearn() -> None:
    """Oracle Bài 3 (tính tay 4 mẫu + bộ dữ liệu thời tiết 14 mẫu) so với sklearn."""
    # 1. Tính tay từ spec.md
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 1, 1])
    X_test = np.array([[0, 0], [1, 1]])
    X_orig = X_train.copy()

    clf = CategoricalNaiveBayes(alpha=1.0).fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    pred = clf.predict(X_test)

    assert np.allclose(proba[0], [0.75, 0.25], atol=1e-8)
    assert int(pred[0]) == 0
    assert np.array_equal(X_train, X_orig)

    sk_clf = CategoricalNB(alpha=1.0).fit(X_train, y_train)
    assert np.allclose(proba, sk_clf.predict_proba(X_test), atol=1e-8)
    assert np.array_equal(pred, sk_clf.predict(X_test))

    # 2. Đề tự đặt ML: bộ dữ liệu thời tiết / chơi thể thao (14 mẫu, 4 đặc trưng, 2 lớp)
    X_weather = np.array(
        [
            [0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [2, 1, 0, 0],
            [2, 2, 1, 0], [2, 2, 1, 1], [1, 2, 1, 1], [0, 1, 0, 0],
            [0, 2, 1, 0], [2, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1],
            [1, 0, 1, 0], [2, 1, 0, 1],
        ]
    )
    y_weather = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0])
    # Mẫu kiểm thử chứa đặc trưng có tần suất 0 ở lớp 0 (ví dụ Outlook=1 chỉ xuất hiện ở lớp 1)
    X_query = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [2, 2, 1, 0]])

    nb_custom = CategoricalNaiveBayes(alpha=1.0).fit(X_weather, y_weather)
    nb_sklearn = CategoricalNB(alpha=1.0).fit(X_weather, y_weather)
    assert np.allclose(
        nb_custom.predict_proba(X_query),
        nb_sklearn.predict_proba(X_query),
        atol=1e-8,
    )
    assert np.array_equal(nb_custom.predict(X_query), nb_sklearn.predict(X_query))

    # 3. Biên lỗi: predict trước fit, alpha < 0
    with pytest.raises(ValueError):
        CategoricalNaiveBayes(alpha=-0.1)
    with pytest.raises(ValueError):
        CategoricalNaiveBayes(alpha=1.0).predict(X_test)


def test_no_banned_apis_in_mathml() -> None:
    """Kiểm tra tự động mathml.py không sử dụng bất kỳ hàm cấm nào trong RULES/spec."""
    banned = [
        "math.comb",
        "math.perm",
        "math.factorial",
        "np.mean",
        "np.var",
        "np.std",
        "np.cov",
        "np.corrcoef",
        "scipy",
        "sklearn",
        "rng.exponential",
        "rng.normal",
        "rng.multivariate_normal",
        "np.linalg.cholesky",
    ]
    with open(mathml.__file__, "r", encoding="utf-8") as f:
        source = f.read()
    found = [token for token in banned if token in source]
    assert found == [], f"Phát hiện hàm cấm trong mathml.py: {found}"
