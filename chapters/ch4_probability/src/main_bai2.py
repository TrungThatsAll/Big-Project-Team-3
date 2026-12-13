"""Chương trình chạy Bài 2 (Chương 4): Phân phối, Sinh mẫu, Bất đẳng thức & Vector 1D-2D.

Gọi các hàm tự cài đặt từ ``mathml.py`` (tuân thủ nghiêm ngặt RULES.md và spec.md)
để giải toàn bộ đề mẫu, ví dụ ngược phản biện, thí nghiệm mô phỏng LLN/CLT/Chebyshev
(seed 42) và hỗ trợ nhập dữ liệu trực tiếp qua terminal.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from chapters.ch4_probability.src.mathml import (
    binomial_pmf,
    chebyshev_bound,
    discrete_1d_stats,
    discrete_2d_analysis,
    exponential_cdf,
    exponential_pdf,
    markov_bound,
    min_variance_portfolio,
    normal_cdf,
    normal_pdf,
    poisson_pmf,
    sample_exponential_inv,
    sample_uniform_inv,
    uniform_cdf,
    uniform_pdf,
)


def _sample_mean_and_var(data: np.ndarray) -> tuple[float, float]:
    """Tính trung bình và phương sai mẫu (công thức 2 lượt, tự cài bằng phép tổng cơ bản)."""
    arr = np.array(data, dtype=np.float64, copy=True)
    n = arr.size
    if n == 0:
        raise ValueError("Mảng mẫu không được rỗng.")
    mean_val = float(np.sum(arr)) / float(n)
    diff = arr - mean_val
    var_val = float(np.sum(diff * diff)) / float(n)
    return mean_val, var_val


def solve_distributions_summary() -> dict[str, Any]:
    """Đánh giá 5 phân phối xác suất cơ bản theo đặc tả Bài 2.

    Gồm:
    - Nhị thức :math:`B(10, 0.25)` tại :math:`k = 2`.
    - Poisson :math:`\\text{Pois}(\\lambda=3.2)` tại :math:`k \\in \\{0, 1, 2, 5\\}`.
    - Chuẩn tắc :math:`\\mathcal{N}(0, 1)` tại :math:`x = 0` và :math:`\\mathcal{N}(2, 1.5^2)`.
    - Đều :math:`U(-1, 3)` tại :math:`x = 1.0`.
    - Mũ :math:`\\text{Exp}(\\lambda=2.0)` tại :math:`x = 0.5`.

    Returns
    -------
    dict[str, Any]
        Từ điển chứa các giá trị PMF/PDF/CDF của 5 phân phối.

    Complexity
    ----------
    Thời gian: :math:`O(1)` cho từng điểm đánh giá.
    """
    binom_val = binomial_pmf(10, 2, 0.25)
    pois_k = np.array([0, 1, 2, 5], dtype=np.int64)
    pois_vals = poisson_pmf(pois_k, 3.2)

    std_norm_pdf_0 = float(normal_pdf(0.0, 0.0, 1.0))
    std_norm_cdf_0 = float(normal_cdf(0.0, 0.0, 1.0))
    norm_pdf_grid = normal_pdf(np.array([-1.0, 2.0, 3.5]), mu=2.0, sigma=1.5)
    norm_cdf_grid = normal_cdf(np.array([-1.0, 2.0, 3.5]), mu=2.0, sigma=1.5)

    unif_pdf_1 = float(uniform_pdf(1.0, -1.0, 3.0))
    unif_cdf_1 = float(uniform_cdf(1.0, -1.0, 3.0))

    expon_pdf_05 = float(exponential_pdf(0.5, 2.0))
    expon_cdf_05 = float(exponential_cdf(0.5, 2.0))

    return {
        "binom_10_2_025": binom_val,
        "poisson_k": pois_k,
        "poisson_pmf_32": pois_vals,
        "std_normal_pdf_0": std_norm_pdf_0,
        "std_normal_cdf_0": std_norm_cdf_0,
        "normal_pdf_2_15": norm_pdf_grid,
        "normal_cdf_2_15": norm_cdf_grid,
        "uniform_pdf_1": unif_pdf_1,
        "uniform_cdf_1": unif_cdf_1,
        "exponential_pdf_05": expon_pdf_05,
        "exponential_cdf_05": expon_cdf_05,
    }


def solve_investment_1d() -> dict[str, Any]:
    """Giải đề mẫu đầu tư 1D (so sánh rủi ro Dự án A vs B) và kiểm tra ổn định số học.

    Công thức toán học
    ------------------
    - Dự án A: :math:`x = [5, 10, 15],\\; p = [0.2, 0.6, 0.2]`.
    - Dự án B: :math:`x = [0, 10, 20],\\; p = [0.2, 0.6, 0.2]`.
    - Kiểm tra ổn định số học (công thức 2 lượt): :math:`x = [10^9+1, 10^9+2, 10^9+3]`
      đều với :math:`p = [1/3, 1/3, 1/3]`, kỳ vọng phương sai bằng :math:`2/3`.

    Returns
    -------
    dict[str, Any]
        Đặc trưng thống kê Dự án A, Dự án B, tên dự án ít rủi ro hơn và kết quả
        kiểm tra ổn định số học.

    Complexity
    ----------
    Thời gian: :math:`O(m \\log m)`.
    """
    probs = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    stats_a = discrete_1d_stats(np.array([5.0, 10.0, 15.0], dtype=np.float64), probs)
    stats_b = discrete_1d_stats(np.array([0.0, 10.0, 20.0], dtype=np.float64), probs)

    safer_project = "A" if stats_a["var"] < stats_b["var"] else "B"

    large_x = np.array([1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0], dtype=np.float64)
    large_p = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    large_stats = discrete_1d_stats(large_x, large_p)

    return {
        "project_a": stats_a,
        "project_b": stats_b,
        "safer_project": safer_project,
        "large_shift_stats": large_stats,
    }


def solve_portfolio_2d_and_counterexample(grid_points: int = 10_000) -> dict[str, Any]:
    """Giải đề mẫu cổ phiếu-trái phiếu 2D, đối chiếu grid search và ví dụ ngược Cov=0.

    Công thức toán học
    ------------------
    1. Cổ phiếu-trái phiếu 2D: :math:`X \\in \\{0, 2\\}, Y \\in \\{0, 2\\}`,
       ``joint = [[0.4, 0.1], [0.1, 0.4]]``. Tính phân phối biên, Cov, :math:`\\rho`,
       :math:`E[Y\\mid X]`, kiểm chứng Luật kỳ vọng toàn phần :math:`E[E[Y\\mid X]] = E[Y]`,
       và tìm :math:`s^*` tối thiểu hóa :math:`\\operatorname{Var}(sX + (1-s)Y)`.
    2. Đối chiếu trực tiếp nghiệm giải tích :math:`(s^*, \\operatorname{Var}_{\\min})` với
       grid search trên ``grid_points`` điểm trong :math:`[0, 1]`.
    3. Ví dụ ngược phản biện: :math:`X \\in \\{-1, 0, 1\\}` đều, :math:`Y = X^2` cho
       :math:`\\operatorname{Cov}(X, Y) = 0` nhưng :math:`P(X=0, Y=1) = 0 \\ne P(X=0)P(Y=1)`.

    Parameters
    ----------
    grid_points : int, optional
        Số điểm lưới trong ``[0, 1]`` để đối chiếu tối ưu danh mục. Mặc định ``10_000``.

    Returns
    -------
    dict[str, Any]
        Kết quả phân tích 2D, tối ưu danh mục, kết quả grid search và ví dụ ngược.

    Raises
    ------
    ValueError
        Nếu ``grid_points < 2``.

    Complexity
    ----------
    Thời gian: :math:`O(m \\cdot k + \\text{grid\\_points})`.
    """
    if isinstance(grid_points, (bool, np.bool_)) or not isinstance(grid_points, (int, np.integer)):
        raise ValueError("grid_points phải là số nguyên.")
    if int(grid_points) < 2:
        raise ValueError(f"grid_points phải >= 2, nhận được {grid_points}.")

    x = np.array([0.0, 2.0], dtype=np.float64)
    y = np.array([0.0, 2.0], dtype=np.float64)
    joint = np.array([[0.4, 0.1], [0.1, 0.4]], dtype=np.float64)

    analysis = discrete_2d_analysis(x, y, joint)
    s_star, min_var, exp_ret = min_variance_portfolio(x, y, joint)

    # Đối chiếu grid search trên [0, 1]
    s_grid = np.linspace(0.0, 1.0, int(grid_points), dtype=np.float64)
    var_grid = (
        (s_grid * s_grid) * analysis["var_x"]
        + ((1.0 - s_grid) ** 2) * analysis["var_y"]
        + 2.0 * s_grid * (1.0 - s_grid) * analysis["cov"]
    )
    best_idx = int(np.argmin(var_grid))
    grid_s_best = float(s_grid[best_idx])
    grid_var_best = float(var_grid[best_idx])

    # Ví dụ ngược phản biện: X in {-1, 0, 1} đều, Y = X^2
    x_ce = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
    y_ce = np.array([0.0, 1.0], dtype=np.float64)
    joint_ce = np.array(
        [[0.0, 1.0 / 3.0], [1.0 / 3.0, 0.0], [0.0, 1.0 / 3.0]],
        dtype=np.float64,
    )
    ce_analysis = discrete_2d_analysis(x_ce, y_ce, joint_ce)
    p_x0_y1 = float(joint_ce[1, 1])
    prod_marginals = float(ce_analysis["p_x"][1] * ce_analysis["p_y"][1])
    is_independent = abs(p_x0_y1 - prod_marginals) <= 1e-12

    return {
        "analysis_2d": analysis,
        "s_star": s_star,
        "min_var": min_var,
        "expected_return": exp_ret,
        "grid_s_best": grid_s_best,
        "grid_var_best": grid_var_best,
        "counterexample": {
            "cov": ce_analysis["cov"],
            "corr": ce_analysis["corr"],
            "p_x0_y1": p_x0_y1,
            "p_x0_times_p_y1": prod_marginals,
            "is_independent": is_independent,
        },
    }


def solve_simulation_experiments(
    lam: float = 2.0,
    n_exp: int = 10_000,
    clt_n: int = 50,
    clt_trials: int = 5_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Chạy các thí nghiệm mô phỏng theo Mục 7 spec.md (seed 42).

    Bao gồm:
    1. Sinh mẫu biến đổi ngược ``sample_uniform_inv`` và ``sample_exponential_inv``
       (:math:`\\lambda = 2.0, N = 10\\,000`), kiểm chứng khớp kỳ vọng/phương sai lý thuyết.
    2. Minh họa Luật số lớn (LLN): trung bình tích lũy hội tụ về :math:`\\mu = 1/\\lambda`.
    3. Minh họa Định lý giới hạn trung tâm (CLT): trung bình mẫu :math:`\\bar{X}_n`
       với :math:`n = 50`, lặp ``5000`` lần, đối chiếu với :math:`\\mathcal{N}(\\mu, \\sigma^2/n)`.
    4. So sánh xác suất thực nghiệm :math:`P(|X - \\mu| \\ge k\\sigma)` với cận Chebyshev
       :math:`1/k^2` tại :math:`k \\in \\{1.5, 2.0, 3.0, 4.0\\}` và cận Markov tại :math:`a = 1.5`.

    Parameters
    ----------
    lam : float, optional
        Tham số tốc độ phân phối Mũ (:math:`\\lambda > 0`). Mặc định ``2.0``.
    n_exp : int, optional
        Số mẫu phân phối Mũ (``n_exp > 0``). Mặc định ``10_000``.
    clt_n : int, optional
        Cỡ mẫu mỗi lần lặp trong thí nghiệm CLT (``clt_n > 0``). Mặc định ``50``.
    clt_trials : int, optional
        Số lần lặp trong thí nghiệm CLT (``clt_trials > 0``). Mặc định ``5_000``.
    seed : int, optional
        Hạt giống cố định. Mặc định ``42``.

    Returns
    -------
    dict[str, Any]
        Kết quả thống kê của 4 thí nghiệm mô phỏng.

    Raises
    ------
    ValueError
        Nếu tham số đầu vào không dương.

    Complexity
    ----------
    Thời gian: :math:`O(n_{\\text{exp}} + \\text{clt\\_n} \\cdot \\text{clt\\_trials})`.
    """
    if lam <= 0.0:
        raise ValueError(f"lam phải > 0, nhận được {lam}.")
    if n_exp <= 0 or clt_n <= 0 or clt_trials <= 0:
        raise ValueError("n_exp, clt_n và clt_trials đều phải > 0.")

    theo_mean = 1.0 / float(lam)
    theo_var = 1.0 / float(lam * lam)
    theo_std = 1.0 / float(lam)

    # 1. Sinh mẫu Uniform & Exponential
    unif_samples = sample_uniform_inv(0.0, 4.0, size=n_exp, seed=seed)
    unif_mean, unif_var = _sample_mean_and_var(unif_samples)

    exp_samples = sample_exponential_inv(lam=lam, size=n_exp, seed=seed)
    exp_mean, exp_var = _sample_mean_and_var(exp_samples)

    # 2. Luật số lớn (LLN) tại các mốc cỡ mẫu tăng dần
    lln_checkpoints: list[dict[str, float]] = []
    for n_cut in (100, 1_000, 5_000, n_exp):
        if n_cut <= n_exp:
            m_cut = float(np.sum(exp_samples[:n_cut])) / float(n_cut)
            lln_checkpoints.append(
                {
                    "n": float(n_cut),
                    "running_mean": m_cut,
                    "abs_err": abs(m_cut - theo_mean),
                }
            )

    # 3. Định lý giới hạn trung tâm (CLT): clt_trials lần lặp, mỗi lần clt_n mẫu Exp(lam)
    clt_raw = sample_exponential_inv(lam=lam, size=clt_n * clt_trials, seed=seed + 1)
    clt_matrix = clt_raw.reshape((clt_trials, clt_n))
    sample_means = np.sum(clt_matrix, axis=1) / float(clt_n)
    clt_emp_mean, clt_emp_var = _sample_mean_and_var(sample_means)
    clt_theo_var = theo_var / float(clt_n)
    clt_theo_std = math.sqrt(clt_theo_var)

    # Kiểm tra tỷ lệ nằm trong +-1.96 sigma so với chuẩn tắc (~0.95)
    z_scores = (sample_means - theo_mean) / clt_theo_std
    clt_within_196 = float(np.sum(np.abs(z_scores) <= 1.96)) / float(clt_trials)
    theo_within_196 = float(normal_cdf(1.96, 0.0, 1.0)) - float(normal_cdf(-1.96, 0.0, 1.0))

    # 4. Bất đẳng thức Chebyshev tại k in {1.5, 2, 3, 4} và Markov tại a = 1.5
    chebyshev_table: list[dict[str, float | bool]] = []
    for k_val in (1.5, 2.0, 3.0, 4.0):
        eps = k_val * theo_std
        emp_prob = float(np.sum(np.abs(exp_samples - theo_mean) >= eps)) / float(n_exp)
        bound_val = chebyshev_bound(theo_var, eps)
        chebyshev_table.append(
            {
                "k": k_val,
                "empirical_prob": emp_prob,
                "chebyshev_bound": bound_val,
                "holds": bool(emp_prob <= bound_val + 1e-12),
            }
        )

    markov_a = 1.5
    markov_emp = float(np.sum(exp_samples >= markov_a)) / float(n_exp)
    markov_upper = markov_bound(theo_mean, markov_a)

    return {
        "lam": float(lam),
        "theo_mean": theo_mean,
        "theo_var": theo_var,
        "uniform_summary": {"mean": unif_mean, "var": unif_var, "theo_mean": 2.0, "theo_var": 16.0 / 12.0},
        "exp_summary": {"mean": exp_mean, "var": exp_var},
        "lln_checkpoints": lln_checkpoints,
        "clt_summary": {
            "n": clt_n,
            "trials": clt_trials,
            "emp_mean": clt_emp_mean,
            "theo_mean": theo_mean,
            "emp_var": clt_emp_var,
            "theo_var": clt_theo_var,
            "emp_within_196": clt_within_196,
            "theo_within_196": theo_within_196,
        },
        "chebyshev_table": chebyshev_table,
        "markov_check": {
            "a": markov_a,
            "empirical_prob": markov_emp,
            "markov_bound": markov_upper,
            "holds": bool(markov_emp <= markov_upper + 1e-12),
        },
    }


def _print_all_presets() -> None:
    """In toàn bộ kết quả đề mẫu, ví dụ ngược và thí nghiệm mô phỏng Bài 2 ra terminal."""
    print("\n================ BÀI 2.1: 5 PHÂN PHỐI XÁC SUẤT CƠ BẢN ================")
    dist = solve_distributions_summary()
    print(f"Binomial(10, 0.25) tại k=2:      PMF = {dist['binom_10_2_025']:.8f}")
    print(f"Poisson(3.2) tại k=[0,1,2,5]:    PMF = {np.round(dist['poisson_pmf_32'], 8)}")
    print(f"Normal(0, 1) tại x=0:            PDF = {dist['std_normal_pdf_0']:.8f}, CDF = {dist['std_normal_cdf_0']:.8f}")
    print(f"Uniform(-1, 3) tại x=1.0:        PDF = {dist['uniform_pdf_1']:.8f}, CDF = {dist['uniform_cdf_1']:.8f}")
    print(f"Exponential(2.0) tại x=0.5:      PDF = {dist['exponential_pdf_05']:.8f}, CDF = {dist['exponential_cdf_05']:.8f}")

    print("\n=========== BÀI 2.2: ĐỀ MẪU ĐẦU TƯ 1D & ỔN ĐỊNH SỐ HỌC ===========")
    inv = solve_investment_1d()
    print(f"Dự án A: E={inv['project_a']['mean']:.4f}, Var={inv['project_a']['var']:.4f}, Std={inv['project_a']['std']:.4f}")
    print(f"Dự án B: E={inv['project_b']['mean']:.4f}, Var={inv['project_b']['var']:.4f}, Std={inv['project_b']['std']:.4f}")
    print(f"Kết luận: Dự án {inv['safer_project']} ít rủi ro hơn.")
    print(f"Ổn định số học (10^9 + {{1,2,3}}): Var = {inv['large_shift_stats']['var']:.10f} (lý thuyết: 0.6666666667)")

    print("\n======= BÀI 2.3: CỔ PHIẾU - TRÁI PHIẾU 2D & VÍ DỤ NGƯỢC COV=0 =======")
    port = solve_portfolio_2d_and_counterexample(grid_points=10_000)
    a2d = port["analysis_2d"]
    print(f"Biên p_X = {a2d['p_x']}, p_Y = {a2d['p_y']}")
    print(f"E[X] = {a2d['mean_x']:.4f}, D[X] = {a2d['var_x']:.4f} | E[Y] = {a2d['mean_y']:.4f}, D[Y] = {a2d['var_y']:.4f}")
    print(f"Cov(X, Y) = {a2d['cov']:.4f}, Corr(X, Y) = {a2d['corr']:.4f}")
    print(f"E[Y | X] = {a2d['cond_exp_y_given_x']} | E[E[Y | X]] = {a2d['law_total_exp']:.4f} == E[Y]")
    print(f"Danh mục tối ưu: s* = {port['s_star']:.6f}, Var_min = {port['min_var']:.6f}, E[W] = {port['expected_return']:.6f}")
    print(f"Grid search (10,000 điểm): s = {port['grid_s_best']:.6f}, Var = {port['grid_var_best']:.6f}")
    ce = port["counterexample"]
    print(
        f"Ví dụ ngược (Y = X^2): Cov = {ce['cov']:.4f}, P(X=0,Y=1) = {ce['p_x0_y1']:.4f} "
        f"!= P(X=0)P(Y=1) = {ce['p_x0_times_p_y1']:.4f} -> Độc lập: {ce['is_independent']}"
    )

    print("\n========= BÀI 2.4: THÍ NGHIỆM MÔ PHỎNG LLN, CLT & CHEBYSHEV =========")
    sim = solve_simulation_experiments(seed=42)
    print(
        f"Exp(lam=2.0, N=10,000): mean = {sim['exp_summary']['mean']:.5f} (lý thuyết {sim['theo_mean']:.5f}), "
        f"var = {sim['exp_summary']['var']:.5f} (lý thuyết {sim['theo_var']:.5f})"
    )
    clt = sim["clt_summary"]
    print(
        f"CLT (n={clt['n']}, {clt['trials']} lần lặp): "
        f"mean(X_bar) = {clt['emp_mean']:.5f}, var(X_bar) = {clt['emp_var']:.6f} "
        f"(lý thuyết {clt['theo_var']:.6f}), P(|Z|<=1.96) = {clt['emp_within_196']:.4f}"
    )
    print(f"{'k':>5} | {'P_emp(|X-mu|>=k*std)':>20} | {'Chebyshev (1/k^2)':>18} | {'Thỏa mãn'}")
    print("-" * 62)
    for row in sim["chebyshev_table"]:
        print(
            f"{row['k']:>5.1f} | {row['empirical_prob']:>20.6f} | "
            f"{row['chebyshev_bound']:>18.6f} | {row['holds']}"
        )
    mk = sim["markov_check"]
    print(
        f"Markov (a={mk['a']}): P_emp(X>=a) = {mk['empirical_prob']:.6f} <= "
        f"E[X]/a = {mk['markov_bound']:.6f} -> Thỏa mãn: {mk['holds']}"
    )


def _run_custom_1d_cli() -> None:
    """Cho phép người dùng nhập tay biến ngẫu nhiên rời rạc 1D."""
    print("\n--- TỰ NHẬP BIẾN NGẪU NHIÊN RỜI RẠC 1D ---")
    try:
        vals_raw = input("Nhập các giá trị x (cách nhau bởi dấu cách): ").strip().split()
        probs_raw = input("Nhập các xác suất p (tổng = 1): ").strip().split()
        vals = np.array([float(v) for v in vals_raw], dtype=np.float64)
        probs = np.array([float(v) for v in probs_raw], dtype=np.float64)
        res = discrete_1d_stats(vals, probs)
        print(f"Kết quả 1D: {res}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def _run_custom_2d_cli() -> None:
    """Cho phép người dùng nhập tay bảng phân phối đồng thời 2D và tối ưu danh mục."""
    print("\n--- TỰ NHẬP VECTOR NGẪU NHIÊN 2D & DANH MỤC TỐI ƯU ---")
    try:
        x_vals = np.array([float(v) for v in input("Nhập giá trị X: ").strip().split()], dtype=np.float64)
        y_vals = np.array([float(v) for v in input("Nhập giá trị Y: ").strip().split()], dtype=np.float64)
        rows = []
        for i in range(x_vals.size):
            r = [float(v) for v in input(f"  Hàng xác suất ứng với X={x_vals[i]}: ").strip().split()]
            rows.append(r)
        joint = np.array(rows, dtype=np.float64)
        res_2d = discrete_2d_analysis(x_vals, y_vals, joint)
        s_star, min_var, exp_ret = min_variance_portfolio(x_vals, y_vals, joint)
        print(f"\nCov(X,Y) = {res_2d['cov']:.6f}, Corr(X,Y) = {res_2d['corr']:.6f}")
        print(f"E[Y|X] = {res_2d['cond_exp_y_given_x']}")
        print(f"Danh mục tối ưu: s* = {s_star:.6f}, Var_min = {min_var:.6f}, E[W] = {exp_ret:.6f}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def main() -> None:
    """Menu điều phối chính cho Bài 2 (Chương 4)."""
    print("=== CHƯƠNG 4 - BÀI 2: PHÂN PHỐI, SINH MẪU, BĐT & VECTOR 1D-2D ===")
    print("  1. Chạy toàn bộ đề mẫu, ví dụ ngược & thí nghiệm mô phỏng (mặc định)")
    print("  2. Tự nhập biến ngẫu nhiên rời rạc 1D")
    print("  3. Tự nhập bảng phân phối đồng thời 2D & tối ưu danh mục")

    choice = input("Chọn chế độ (1/2/3, mặc định 1): ").strip() or "1"
    if choice == "2":
        _run_custom_1d_cli()
    elif choice == "3":
        _run_custom_2d_cli()
    else:
        _print_all_presets()


if __name__ == "__main__":
    main()
