"""Unit tests chuẩn pytest cho main_bai2.py (Chương 4 - Bài 2).

Kiểm chứng toàn bộ 5 phân phối (đối chiếu scipy.stats), đề mẫu đầu tư 1D,
cổ phiếu-trái phiếu 2D (đối chiếu grid search 10.000 điểm), ví dụ ngược Cov=0,
thí nghiệm LLN/CLT/Chebyshev/Markov, trường hợp biên, CLI và rà soát hàm cấm.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from chapters.ch4_probability.src import main_bai2
from chapters.ch4_probability.src.main_bai2 import (
    main,
    solve_distributions_summary,
    solve_investment_1d,
    solve_portfolio_2d_and_counterexample,
    solve_simulation_experiments,
)


def test_distributions_summary_vs_scipy_oracle() -> None:
    """Đối chiếu cả 5 phân phối trong Bài 2 với scipy.stats (atol=1e-8, rtol=1e-6)."""
    res = solve_distributions_summary()

    assert np.isclose(res["binom_10_2_025"], float(stats.binom.pmf(2, 10, 0.25)), rtol=1e-6, atol=1e-8)
    assert np.allclose(
        res["poisson_pmf_32"],
        stats.poisson.pmf(res["poisson_k"], 3.2),
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.isclose(res["std_normal_pdf_0"], 1.0 / math.sqrt(2.0 * math.pi), rtol=1e-6, atol=1e-8)
    assert np.isclose(res["std_normal_cdf_0"], 0.5, rtol=1e-6, atol=1e-8)
    assert np.allclose(
        res["normal_pdf_2_15"],
        stats.norm.pdf(np.array([-1.0, 2.0, 3.5]), loc=2.0, scale=1.5),
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.allclose(
        res["normal_cdf_2_15"],
        stats.norm.cdf(np.array([-1.0, 2.0, 3.5]), loc=2.0, scale=1.5),
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.isclose(res["uniform_pdf_1"], float(stats.uniform.pdf(1.0, loc=-1.0, scale=4.0)), rtol=1e-6, atol=1e-8)
    assert np.isclose(res["uniform_cdf_1"], float(stats.uniform.cdf(1.0, loc=-1.0, scale=4.0)), rtol=1e-6, atol=1e-8)
    assert np.isclose(res["exponential_pdf_05"], float(stats.expon.pdf(0.5, scale=0.5)), rtol=1e-6, atol=1e-8)
    assert np.isclose(res["exponential_cdf_05"], float(stats.expon.cdf(0.5, scale=0.5)), rtol=1e-6, atol=1e-8)


def test_investment_1d_and_large_shift_stability() -> None:
    """Đối chiếu đề mẫu đầu tư 1D và ổn định số học 10^9 + {1, 2, 3}."""
    res = solve_investment_1d()
    assert np.isclose(res["project_a"]["mean"], 10.0, atol=1e-8)
    assert np.isclose(res["project_a"]["var"], 10.0, atol=1e-8)
    assert np.isclose(res["project_b"]["mean"], 10.0, atol=1e-8)
    assert np.isclose(res["project_b"]["var"], 40.0, atol=1e-8)
    assert res["safer_project"] == "A"
    assert np.isclose(res["large_shift_stats"]["var"], 2.0 / 3.0, rtol=1e-6, atol=1e-8)


def test_portfolio_2d_grid_search_and_counterexample() -> None:
    """Đối chiếu bài toán 2D, tối ưu danh mục vs grid search 10.000 điểm và ví dụ ngược."""
    res = solve_portfolio_2d_and_counterexample(grid_points=10_000)
    a2d = res["analysis_2d"]

    assert np.allclose(a2d["p_x"], [0.5, 0.5], atol=1e-8)
    assert np.allclose(a2d["p_y"], [0.5, 0.5], atol=1e-8)
    assert np.isclose(a2d["cov"], 0.6, atol=1e-8)
    assert np.isclose(a2d["corr"], 0.6, atol=1e-8)
    assert np.allclose(a2d["cond_exp_y_given_x"], [0.4, 1.6], atol=1e-8)
    assert np.isclose(a2d["law_total_exp"], a2d["mean_y"], atol=1e-8)

    # Tối ưu danh mục khớp với nghiệm tính tay và grid search
    assert np.isclose(res["s_star"], 0.5, atol=1e-8)
    assert np.isclose(res["min_var"], 0.8, atol=1e-8)
    assert abs(res["s_star"] - res["grid_s_best"]) < 1e-3
    assert abs(res["min_var"] - res["grid_var_best"]) < 1e-6

    # Ví dụ ngược: Cov = 0 nhưng không độc lập
    ce = res["counterexample"]
    assert np.isclose(ce["cov"], 0.0, atol=1e-8)
    assert np.isclose(ce["p_x0_y1"], 0.0, atol=1e-8)
    assert np.isclose(ce["p_x0_times_p_y1"], 2.0 / 9.0, atol=1e-8)
    assert ce["is_independent"] is False


def test_simulation_lln_clt_chebyshev_markov() -> None:
    """Kiểm chứng thí nghiệm mô phỏng (seed 42): Exp, LLN, CLT, Chebyshev và Markov."""
    sim = solve_simulation_experiments(lam=2.0, n_exp=10_000, clt_n=50, clt_trials=5_000, seed=42)

    # Exp(lam=2.0): E=0.5, Var=0.25
    assert abs(sim["exp_summary"]["mean"] - 0.5) < 2e-2
    assert abs(sim["exp_summary"]["var"] - 0.25) < 3e-2

    # LLN: sai số tại N=10.000 nhỏ
    assert sim["lln_checkpoints"][-1]["abs_err"] < 2e-2

    # CLT: trung bình & phương sai của X_bar khớp lý thuyết, tỷ lệ |Z|<=1.96 gần 0.95
    clt = sim["clt_summary"]
    assert abs(clt["emp_mean"] - clt["theo_mean"]) < 1e-2
    assert abs(clt["emp_var"] - clt["theo_var"]) < 1e-3
    assert abs(clt["emp_within_196"] - clt["theo_within_196"]) < 2e-2

    # Bất đẳng thức Chebyshev tại k in {1.5, 2, 3, 4} và Markov đều thỏa mãn
    assert len(sim["chebyshev_table"]) == 4
    assert all(row["holds"] for row in sim["chebyshev_table"])
    assert sim["markov_check"]["holds"] is True


def test_bai2_edge_cases() -> None:
    """Kiểm tra các trường hợp biên bắt buộc ném ValueError."""
    with pytest.raises(ValueError):
        solve_portfolio_2d_and_counterexample(grid_points=1)
    with pytest.raises(ValueError):
        solve_simulation_experiments(lam=0.0)
    with pytest.raises(ValueError):
        solve_simulation_experiments(lam=-2.0)
    with pytest.raises(ValueError):
        solve_simulation_experiments(n_exp=0)
    with pytest.raises(ValueError):
        solve_simulation_experiments(clt_n=0)


def test_cli_preset_mode_runs_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kiểm tra luồng CLI mặc định (chế độ 1) in đủ các kết quả chính."""
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    main()
    captured = capsys.readouterr().out
    assert "Dự án A ít rủi ro hơn" in captured
    assert "Cov(X, Y) = 0.6000" in captured
    assert "s* = 0.500000" in captured
    assert "Var_min = 0.800000" in captured
    assert "Độc lập: False" in captured
    assert "Chebyshev" in captured


def test_no_banned_apis_in_main_bai2() -> None:
    """Đảm bảo main_bai2.py không gọi trực tiếp bất kỳ hàm cấm nào trong RULES/spec."""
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
    with open(main_bai2.__file__, "r", encoding="utf-8") as f:
        source = f.read()
    found = [token for token in banned if token in source]
    assert found == [], f"Phát hiện hàm cấm trong main_bai2.py: {found}"
