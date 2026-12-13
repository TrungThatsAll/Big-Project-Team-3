"""Chương trình chạy Bài 3 (Chương 4): Chuẩn nhiều chiều (Cholesky) & Categorical Naive Bayes.

Gọi các hàm/lớp tự cài đặt từ ``mathml.py`` (tuân thủ nghiêm ngặt RULES.md và spec.md)
để giải toàn bộ đề mẫu, đề tự đặt ML (phân loại thời tiết 14 mẫu) và hỗ trợ nhập liệu
trực tiếp qua terminal.
"""

from __future__ import annotations

from typing import Any

import numpy as np

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from chapters.ch4_probability.src.mathml import (
    CategoricalNaiveBayes,
    cholesky,
    estimate_mvn_params,
    sample_mvn,
)

# Bộ dữ liệu đề tự đặt ML: Thời tiết / Chơi thể thao (14 mẫu, 4 đặc trưng rời rạc, 2 lớp)
# Đặc trưng 0 (Outlook):     0 = Sunny, 1 = Overcast, 2 = Rain
# Đặc trưng 1 (Temperature): 0 = Hot,   1 = Mild,     2 = Cool
# Đặc trưng 2 (Humidity):    0 = High,  1 = Normal
# Đặc trưng 3 (Wind):        0 = Weak,  1 = Strong
# Nhãn (Play):               0 = No,    1 = Yes
WEATHER_X_TRAIN = np.array(
    [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [1, 0, 0, 0],
        [2, 1, 0, 0],
        [2, 2, 1, 0],
        [2, 2, 1, 1],
        [1, 2, 1, 1],
        [0, 1, 0, 0],
        [0, 2, 1, 0],
        [2, 1, 1, 0],
        [0, 1, 1, 1],
        [1, 1, 0, 1],
        [1, 0, 1, 0],
        [2, 1, 0, 1],
    ],
    dtype=np.int64,
)
WEATHER_Y_TRAIN = np.array(
    [0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0],
    dtype=np.int64,
)


def solve_mvn_experiment(
    n_samples: int = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Giải bài toán sinh mẫu Chuẩn nhiều chiều (Cholesky + Box-Muller) và ước lượng tham số.

    Công thức toán học
    ------------------
    Với :math:`\\mu = [1.0, -2.0]^T` và
    :math:`\\Lambda = \\begin{bmatrix} 2.0 & 0.8 \\\\ 0.8 & 1.0 \\end{bmatrix}`:
    1. Phân rã Cholesky :math:`\\Lambda = L L^T`.
    2. Sinh :math:`N` mẫu :math:`X = \\mu + L Z` từ :math:`Z \\sim \\mathcal{N}(0, I_2)`.
    3. Ước lượng lại :math:`\\hat{\\mu}` và :math:`\\hat{\\Lambda}` từ mẫu và đo sai số
       chuẩn vô cùng :math:`\\|\\hat{\\mu} - \\mu\\|_\\infty`, :math:`\\|\\hat{\\Lambda} - \\Lambda\\|_\\infty`.

    Parameters
    ----------
    n_samples : int, optional
        Số lượng mẫu cần sinh (``n_samples >= 2``). Mặc định ``100_000``.
    seed : int, optional
        Hạt giống cố định. Mặc định ``42``.

    Returns
    -------
    dict[str, Any]
        Từ điển chứa ``mu``, ``cov``, ``L``, ``samples``, ``mu_hat``, ``cov_hat``,
        ``err_mu_inf`` và ``err_cov_inf``.

    Raises
    ------
    ValueError
        Nếu ``n_samples < 2`` hoặc ``seed < 0``.

    Complexity
    ----------
    Thời gian: :math:`O(d^3 + N \\cdot d^2)`. Không gian: :math:`O(N \\cdot d)`.
    """
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)):
        raise ValueError("n_samples phải là số nguyên.")
    if int(n_samples) < 2:
        raise ValueError(
            f"Cần n_samples >= 2 để ước lượng hiệp phương sai hiệu chỉnh, nhận được {n_samples}."
        )

    mu = np.array([1.0, -2.0], dtype=np.float64)
    cov = np.array([[2.0, 0.8], [0.8, 1.0]], dtype=np.float64)

    L = cholesky(cov)
    samples = sample_mvn(mu, cov, n_samples=int(n_samples), seed=seed)
    mu_hat, cov_hat = estimate_mvn_params(samples)

    err_mu_inf = float(np.max(np.abs(mu_hat - mu)))
    err_cov_inf = float(np.max(np.abs(cov_hat - cov)))

    return {
        "mu": mu,
        "cov": cov,
        "L": L,
        "samples": samples,
        "mu_hat": mu_hat,
        "cov_hat": cov_hat,
        "err_mu_inf": err_mu_inf,
        "err_cov_inf": err_cov_inf,
    }


def solve_naive_bayes_manual_oracle(alpha: float = 1.0) -> dict[str, Any]:
    """Giải bài toán Categorical Naive Bayes tính tay (4 mẫu, 2 đặc trưng, 2 lớp).

    Công thức toán học
    ------------------
    Với ``X_train = [[0,0], [0,1], [1,0], [1,1]]``, ``y_train = [0, 0, 1, 1]`` và
    ``alpha = 1.0``, tại ``x_test = [0, 0]``:
    - Lớp 0: :math:`0.5 \\cdot (3/4) \\cdot 0.5 = 3/16`
    - Lớp 1: :math:`0.5 \\cdot (1/4) \\cdot 0.5 = 1/16`
    - Hậu nghiệm: :math:`P(y=0 \\mid x) = 0.75,\\; P(y=1 \\mid x) = 0.25,\\; \\hat{y} = 0`.

    Parameters
    ----------
    alpha : float, optional
        Tham số làm trơn Laplace (``alpha >= 0``). Mặc định ``1.0``.

    Returns
    -------
    dict[str, Any]
        Từ điển gồm ``X_train``, ``y_train``, ``X_test``, ``proba`` và ``pred``.

    Raises
    ------
    ValueError
        Nếu ``alpha < 0``.

    Complexity
    ----------
    Thời gian: :math:`O(N \\cdot d + M \\cdot C \\cdot d)`.
    """
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    y_train = np.array([0, 0, 1, 1], dtype=np.int64)
    X_test = np.array([[0, 0], [1, 1]], dtype=np.int64)

    clf = CategoricalNaiveBayes(alpha=alpha).fit(X_train, y_train)
    proba = clf.predict_proba(X_test)
    pred = clf.predict(X_test)

    return {
        "alpha": float(alpha),
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "proba": proba,
        "pred": pred,
    }


def solve_naive_bayes_weather(alpha: float = 1.0) -> dict[str, Any]:
    """Giải đề tự đặt ML: Phân loại thời tiết / chơi thể thao (14 mẫu, 4 đặc trưng, 2 lớp).

    Huấn luyện ``CategoricalNaiveBayes(alpha=alpha)`` trên 14 mẫu thời tiết chuẩn và
    dự đoán trên 3 mẫu kiểm thử, bao gồm mẫu có ``Outlook = 1 (Overcast)`` (tần suất
    bằng 0 ở lớp ``No``) để kiểm chứng khả năng tránh xác suất 0 nhờ làm trơn Laplace.

    Parameters
    ----------
    alpha : float, optional
        Tham số làm trơn Laplace (``alpha >= 0``). Mặc định ``1.0``.

    Returns
    -------
    dict[str, Any]
        Mô hình đã huấn luyện, độ chính xác trên tập huấn luyện, các mẫu truy vấn,
        xác suất hậu nghiệm và nhãn dự đoán.

    Raises
    ------
    ValueError
        Nếu ``alpha < 0``.

    Complexity
    ----------
    Thời gian: :math:`O(N \\cdot d + M \\cdot C \\cdot d)`.
    """
    X_train = WEATHER_X_TRAIN.copy()
    y_train = WEATHER_Y_TRAIN.copy()
    X_query = np.array(
        [
            [1, 0, 0, 0],  # Overcast, Hot, High, Weak (Outlook=1 có tần suất 0 ở lớp 0)
            [0, 0, 0, 1],  # Sunny, Hot, High, Strong
            [2, 2, 1, 0],  # Rain, Cool, Normal, Weak
        ],
        dtype=np.int64,
    )

    clf = CategoricalNaiveBayes(alpha=alpha).fit(X_train, y_train)
    train_pred = clf.predict(X_train)
    train_acc = float(np.sum(train_pred == y_train)) / float(y_train.size)

    query_proba = clf.predict_proba(X_query)
    query_pred = clf.predict(X_query)

    return {
        "alpha": float(alpha),
        "model": clf,
        "X_train": X_train,
        "y_train": y_train,
        "train_accuracy": train_acc,
        "X_query": X_query,
        "query_proba": query_proba,
        "query_pred": query_pred,
    }


def _print_all_presets() -> None:
    """In toàn bộ kết quả Bài 3 (Chuẩn nhiều chiều & Categorical Naive Bayes) ra terminal."""
    print("\n======== BÀI 3.1: CHUẨN NHIỀU CHIỀU (CHOLESKY + BOX-MULLER) ========")
    mvn = solve_mvn_experiment(n_samples=100_000, seed=42)
    print(f"Kỳ vọng lý thuyết mu = {mvn['mu']}")
    print(f"Hiệp phương sai lý thuyết cov =\n{mvn['cov']}")
    print(f"Nhân tử Cholesky L =\n{np.round(mvn['L'], 6)}")
    print(f"Ước lượng từ 100,000 mẫu (seed=42):")
    print(f"  mu_hat  = {np.round(mvn['mu_hat'], 6)}  (||mu_hat - mu||_inf = {mvn['err_mu_inf']:.2e})")
    print(f"  cov_hat =\n{np.round(mvn['cov_hat'], 6)}")
    print(f"  ||cov_hat - cov||_inf = {mvn['err_cov_inf']:.2e}")

    print("\n====== BÀI 3.2: CATEGORICAL NAIVE BAYES (ORACLE TÍNH TAY 4 MẪU) ======")
    nb_manual = solve_naive_bayes_manual_oracle(alpha=1.0)
    print("Với x_test = [0, 0] và [1, 1] (alpha = 1.0):")
    for idx, x_row in enumerate(nb_manual["X_test"]):
        print(
            f"  x = {x_row.tolist()} -> P(y|x) = {np.round(nb_manual['proba'][idx], 8)}, "
            f"y_hat = {int(nb_manual['pred'][idx])}"
        )

    print("\n===== BÀI 3.3: ĐỀ TỰ ĐẶT ML - PHÂN LOẠI THỜI TIẾT (14 MẪU, 4 ĐẶC TRƯNG) =====")
    nb_weather = solve_naive_bayes_weather(alpha=1.0)
    print(f"Độ chính xác trên tập huấn luyện (14 mẫu): {nb_weather['train_accuracy'] * 100:.2f}%")
    query_labels = [
        "Overcast, Hot, High, Weak",
        "Sunny, Hot, High, Strong",
        "Rain, Cool, Normal, Weak",
    ]
    for idx, desc in enumerate(query_labels):
        p_row = nb_weather["query_proba"][idx]
        pred_lbl = "Yes (1)" if int(nb_weather["query_pred"][idx]) == 1 else "No (0)"
        print(
            f"  Mẫu {idx + 1} [{desc}]: P(No)={p_row[0]:.6f}, P(Yes)={p_row[1]:.6f} -> Dự đoán: {pred_lbl}"
        )


def _run_custom_mvn_cli() -> None:
    """Cho phép người dùng nhập tay mu, cov và sinh mẫu Chuẩn nhiều chiều."""
    print("\n--- TỰ NHẬP PHÂN PHỐI CHUẨN NHIỀU CHIỀU N(mu, cov) ---")
    try:
        mu = np.array(
            [float(v) for v in input("Nhập vector kỳ vọng mu (cách nhau bởi dấu cách): ").strip().split()],
            dtype=np.float64,
        )
        d = mu.size
        rows = []
        print(f"Nhập ma trận hiệp phương sai đối xứng xác định dương ({d}x{d}):")
        for i in range(d):
            row = [float(v) for v in input(f"  Hàng {i + 1}: ").strip().split()]
            rows.append(row)
        cov = np.array(rows, dtype=np.float64)
        n_samples = int(input("Nhập số mẫu N (mặc định 10000): ").strip() or "10000")
        seed = int(input("Nhập seed (mặc định 42): ").strip() or "42")

        L = cholesky(cov)
        samples = sample_mvn(mu, cov, n_samples=n_samples, seed=seed)
        mu_hat, cov_hat = estimate_mvn_params(samples)
        print(f"\nCholesky L =\n{np.round(L, 6)}")
        print(f"mu_hat  = {np.round(mu_hat, 6)}")
        print(f"cov_hat =\n{np.round(cov_hat, 6)}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def _run_custom_weather_cli() -> None:
    """Cho phép người dùng nhập một mẫu thời tiết mới để dự đoán bằng Categorical Naive Bayes."""
    print("\n--- DỰ ĐOÁN THỜI TIẾT / CHƠI THỂ THAO (CATEGORICAL NAIVE BAYES) ---")
    print("Quy ước mã hóa:")
    print("  Outlook:     0=Sunny, 1=Overcast, 2=Rain")
    print("  Temperature: 0=Hot,   1=Mild,     2=Cool")
    print("  Humidity:    0=High,  1=Normal")
    print("  Wind:        0=Weak,  1=Strong")
    try:
        alpha = float(input("Nhập tham số làm trơn Laplace alpha (mặc định 1.0): ").strip() or "1.0")
        raw = input("Nhập 4 số nguyên (Outlook Temp Humidity Wind, ví dụ 1 0 0 0): ").strip().split()
        if len(raw) != 4:
            raise ValueError("Cần nhập đúng 4 số nguyên cho 4 đặc trưng.")
        x_new = np.array([[int(v) for v in raw]], dtype=np.int64)
        clf = CategoricalNaiveBayes(alpha=alpha).fit(WEATHER_X_TRAIN, WEATHER_Y_TRAIN)
        proba = clf.predict_proba(x_new)[0]
        pred = int(clf.predict(x_new)[0])
        label = "Yes (Chơi)" if pred == 1 else "No (Không chơi)"
        print(f"\nKết quả: P(No)={proba[0]:.6f}, P(Yes)={proba[1]:.6f} -> Dự đoán: {label}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def main() -> None:
    """Menu điều phối chính cho Bài 3 (Chương 4)."""
    print("=== CHƯƠNG 4 - BÀI 3: CHUẨN NHIỀU CHIỀU & CATEGORICAL NAIVE BAYES ===")
    print("  1. Chạy toàn bộ đề mẫu & đề tự đặt ML theo spec.md (mặc định)")
    print("  2. Tự nhập tham số phân phối Chuẩn nhiều chiều N(mu, cov)")
    print("  3. Tự nhập mẫu thời tiết mới để dự đoán (Categorical Naive Bayes)")

    choice = input("Chọn chế độ (1/2/3, mặc định 1): ").strip() or "1"
    if choice == "2":
        _run_custom_mvn_cli()
    elif choice == "3":
        _run_custom_weather_cli()
    else:
        _print_all_presets()


if __name__ == "__main__":
    main()
