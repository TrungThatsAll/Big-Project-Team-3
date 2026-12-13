"""Unit tests chuẩn pytest cho main_bai1.py (Chương 4 - Bài 1).

Kiểm chứng toàn bộ các bài toán đề mẫu, đề tự đặt, tốc độ hội tụ Monte Carlo,
xử lý trường hợp biên, giao diện CLI và đảm bảo không sử dụng hàm cấm.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from chapters.ch4_probability.src import main_bai1
from chapters.ch4_probability.src.main_bai1 import (
    main,
    solve_bayes_4_machines_convergence,
    solve_bayes_workshops,
    solve_comb_and_bernoulli,
)


def test_solve_comb_and_bernoulli_against_oracle() -> None:
    """Đối chiếu kết quả Tổ hợp, Nhị thức (Bernoulli) và Siêu bội với Oracle độc lập."""
    res = solve_comb_and_bernoulli()

    assert res["c_10_3"] == math.comb(10, 3) == 120
    assert res["p_10_3"] == math.perm(10, 3) == 720
    assert np.isclose(res["binom_4_2_05"], 0.375, rtol=1e-6, atol=1e-8)

    # Đề mẫu Bernoulli trắc nghiệm: n=10, p=0.25 -> mode=2
    assert res["quiz_mode_k"] == 2
    assert np.isclose(
        res["quiz_mode_prob"],
        float(stats.binom.pmf(2, 10, 0.25)),
        rtol=1e-6,
        atol=1e-8,
    )

    # An toàn số học n=1000, k=500, p=0.5 không tràn số
    assert np.isclose(
        res["large_log_comb_1000_500"],
        math.log(math.comb(1000, 500)),
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.isclose(
        res["large_binom_1000_500_05"],
        float(stats.binom.pmf(500, 1000, 0.5)),
        rtol=1e-6,
        atol=1e-8,
    )

    # Siêu bội đối chiếu scipy.stats.hypergeom.pmf
    assert np.isclose(
        res["hypergeom_20_7_5_2"],
        float(stats.hypergeom.pmf(2, 20, 7, 5)),
        rtol=1e-6,
        atol=1e-8,
    )


def test_solve_bayes_workshops_oracle_and_mc() -> None:
    """Đối chiếu đề mẫu Bayes 3 phân xưởng (giải tích + Monte Carlo N=10^6)."""
    res = solve_bayes_workshops(n_samples=1_000_000, seed=42)
    expected_post = np.array([6.0 / 31.0, 15.0 / 31.0, 10.0 / 31.0])

    assert np.isclose(res["p_b"], 0.031, rtol=1e-6, atol=1e-8)
    assert np.allclose(res["posteriors"], expected_post, rtol=1e-6, atol=1e-8)
    assert res["most_likely_workshop"] == 2

    # Kiểm chứng sai số Monte Carlo tại N = 10^6 (seed cố định = 42)
    assert res["abs_err_pb"] < 1e-3
    assert res["max_abs_err_post"] < 1e-2


def test_solve_bayes_4_machines_oracle_and_convergence() -> None:
    """Đối chiếu đề tự đặt 4 máy sản xuất và xác minh sai số giảm khi N tăng."""
    res = solve_bayes_4_machines_convergence(
        sample_sizes=(1_000, 10_000, 100_000, 1_000_000),
        seed=42,
    )
    expected_post = np.array([20.0, 60.0, 140.0, 75.0]) / 295.0

    assert np.isclose(res["p_b"], 0.0295, rtol=1e-6, atol=1e-8)
    assert np.allclose(res["posteriors"], expected_post, rtol=1e-6, atol=1e-8)
    assert res["most_likely_machine"] == 3
    assert len(res["convergence"]) == 4

    # Sai số tại N=10^6 phải nhỏ hơn đáng kể so với N=10^3 và nằm trong ngưỡng
    err_small_n = res["convergence"][0]["max_abs_err_post"]
    err_large_n = res["convergence"][-1]["max_abs_err_post"]
    assert res["convergence"][-1]["abs_err_pb"] < 1e-3
    assert err_large_n < err_small_n


def test_bai1_edge_cases() -> None:
    """Kiểm tra các trường hợp biên bắt buộc ném ValueError."""
    with pytest.raises(ValueError):
        solve_bayes_workshops(n_samples=0, seed=42)
    with pytest.raises(ValueError):
        solve_bayes_workshops(n_samples=-10, seed=42)
    with pytest.raises(ValueError):
        solve_bayes_4_machines_convergence(sample_sizes=(), seed=42)
    with pytest.raises(ValueError):
        solve_bayes_4_machines_convergence(sample_sizes=(1000, -5), seed=42)


def test_cli_preset_mode_runs_cleanly(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Kiểm tra luồng CLI mặc định (chế độ 1) in đúng các kết quả chính."""
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    main()
    captured = capsys.readouterr().out
    assert "C(10, 3) = 120" in captured
    assert "P(10, 3) = 720" in captured
    assert "0.03100000" in captured
    assert "Phân xưởng 2" in captured
    assert "0.02950000" in captured
    assert "Máy 3" in captured


def test_no_banned_apis_in_main_bai1() -> None:
    """Đảm bảo main_bai1.py không gọi trực tiếp bất kỳ hàm cấm nào trong RULES/spec."""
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
    ]
    with open(main_bai1.__file__, "r", encoding="utf-8") as f:
        source = f.read()
    found = [token for token in banned if token in source]
    assert found == [], f"Phát hiện hàm cấm trong main_bai1.py: {found}"
