"""Unit tests chuẩn pytest cho main_bai3.py (Chương 4 - Bài 3).

Kiểm chứng sinh mẫu Chuẩn nhiều chiều (Cholesky + Box-Muller), ước lượng tham số
đối chiếu np.mean/np.cov (atol=1e-10), Categorical Naive Bayes (4 mẫu tính tay +
bộ dữ liệu thời tiết 14 mẫu) đối chiếu trực tiếp sklearn.naive_bayes.CategoricalNB
(atol=1e-8), trường hợp biên, CLI và rà soát hàm cấm.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.naive_bayes import CategoricalNB

from chapters.ch4_probability.src import main_bai3
from chapters.ch4_probability.src.main_bai3 import (
    main,
    solve_mvn_experiment,
    solve_naive_bayes_manual_oracle,
    solve_naive_bayes_weather,
)


def test_mvn_experiment_against_oracle() -> None:
    """Đối chiếu Cholesky, sai số ước lượng 100.000 mẫu và np.mean/np.cov (atol=1e-10)."""
    res = solve_mvn_experiment(n_samples=100_000, seed=42)

    # Kiểm chứng phân rã Cholesky: L @ L^T == cov
    assert np.allclose(res["L"] @ res["L"].T, res["cov"], rtol=1e-6, atol=1e-8)
    assert res["samples"].shape == (100_000, 2)

    # Ngưỡng sai số chuẩn vô cùng theo spec.md
    assert res["err_mu_inf"] < 2e-2
    assert res["err_cov_inf"] < 5e-2

    # Đối chiếu trực tiếp estimate_mvn_params với np.mean và np.cov(..., rowvar=False)
    assert np.allclose(res["mu_hat"], np.mean(res["samples"], axis=0), atol=1e-10)
    assert np.allclose(res["cov_hat"], np.cov(res["samples"], rowvar=False), atol=1e-10)


def test_naive_bayes_manual_oracle_and_sklearn() -> None:
    """Đối chiếu bài toán 4 mẫu với tính tay ([0.75, 0.25]) và sklearn CategoricalNB."""
    res = solve_naive_bayes_manual_oracle(alpha=1.0)

    assert np.allclose(res["proba"][0], [0.75, 0.25], atol=1e-8)
    assert int(res["pred"][0]) == 0

    sk_clf = CategoricalNB(alpha=1.0).fit(res["X_train"], res["y_train"])
    assert np.allclose(res["proba"], sk_clf.predict_proba(res["X_test"]), atol=1e-8)
    assert np.array_equal(res["pred"], sk_clf.predict(res["X_test"]))


def test_naive_bayes_weather_14_samples_vs_sklearn() -> None:
    """Đối chiếu đề tự đặt ML (14 mẫu thời tiết, 4 đặc trưng) với sklearn (atol=1e-8)."""
    res = solve_naive_bayes_weather(alpha=1.0)
    assert res["X_train"].shape == (14, 4)
    assert res["train_accuracy"] > 0.85

    sk_clf = CategoricalNB(alpha=1.0).fit(res["X_train"], res["y_train"])
    assert np.allclose(
        res["query_proba"],
        sk_clf.predict_proba(res["X_query"]),
        atol=1e-8,
    )
    assert np.array_equal(res["query_pred"], sk_clf.predict(res["X_query"]))

    # Kiểm chứng mẫu đầu (Outlook=1 có tần suất 0 ở lớp 0) vẫn cho xác suất dương nhờ Laplace
    assert res["query_proba"][0, 0] > 0.0
    assert np.isclose(float(np.sum(res["query_proba"][0])), 1.0, atol=1e-12)


def test_bai3_edge_cases() -> None:
    """Kiểm tra các trường hợp biên bắt buộc ném ValueError."""
    with pytest.raises(ValueError):
        solve_mvn_experiment(n_samples=1, seed=42)
    with pytest.raises(ValueError):
        solve_mvn_experiment(n_samples=0, seed=42)
    with pytest.raises(ValueError):
        solve_naive_bayes_manual_oracle(alpha=-0.5)
    with pytest.raises(ValueError):
        solve_naive_bayes_weather(alpha=-1.0)


def test_cli_preset_mode_runs_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kiểm tra luồng CLI mặc định (chế độ 1) in đủ các kết quả chính."""
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    main()
    captured = capsys.readouterr().out
    assert "CHUẨN NHIỀU CHIỀU" in captured
    assert "Nhân tử Cholesky L" in captured
    assert "[0.75 0.25]" in captured
    assert "PHÂN LOẠI THỜI TIẾT" in captured


def test_no_banned_apis_in_main_bai3() -> None:
    """Đảm bảo main_bai3.py không gọi trực tiếp bất kỳ hàm cấm nào trong RULES/spec."""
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
    with open(main_bai3.__file__, "r", encoding="utf-8") as f:
        source = f.read()
    found = [token for token in banned if token in source]
    assert found == [], f"Phát hiện hàm cấm trong main_bai3.py: {found}"
