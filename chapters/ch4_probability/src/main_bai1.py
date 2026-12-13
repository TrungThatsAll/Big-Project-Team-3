"""Chương trình chạy Bài 1 (Chương 4): Tổ hợp an toàn, Xác suất đầy đủ, Bayes & Monte Carlo.

Gọi các hàm tự cài đặt từ ``mathml.py`` (tuân thủ nghiêm ngặt RULES.md và spec.md)
để giải toàn bộ đề mẫu, đề tự đặt và hỗ trợ nhập dữ liệu trực tiếp qua terminal.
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
    bayes_theorem,
    binomial_pmf,
    hypergeom_pmf,
    log_comb,
    monte_carlo_bayes,
    safe_comb,
    safe_perm,
)


def solve_comb_and_bernoulli() -> dict[str, Any]:
    """Giải nhóm bài toán Tổ hợp an toàn số học, Nhị thức (Bernoulli) và Siêu bội.

    Bao gồm:
    - Tổ hợp & Chỉnh hợp cơ bản: :math:`C(10, 3)`, :math:`P(10, 3)`.
    - Nhị thức tính tay: :math:`n=4, k=2, p=0.5`.
    - Đề mẫu Bernoulli trắc nghiệm: :math:`n=10, p=0.25`, tìm
      :math:`k_{\text{mode}} = \lfloor (n + 1)p \rfloor` và :math:`P(X = k_{\text{mode}})`.
    - Kiểm tra an toàn số học với :math:`n` lớn: :math:`n=1000, k=500, p=0.5`.
    - Minh họa phân phối Siêu bội: :math:`N=20, K=7, n=5, k=2`.

    Returns
    -------
    dict[str, Any]
        Từ điển chứa toàn bộ kết quả tính toán cho phần Tổ hợp & Nhị thức.

    Complexity
    ----------
    Thời gian: :math:`O(n)` cho ``safe_comb`` và :math:`O(1)` cho các hàm PMF miền log.
    """
    c_10_3 = safe_comb(10, 3)
    p_10_3 = safe_perm(10, 3)
    binom_4_2 = binomial_pmf(4, 2, 0.5)

    # Đề mẫu Bernoulli trắc nghiệm: n = 10, p = 0.25
    quiz_n = 10
    quiz_p = 0.25
    quiz_mode_k = math.floor((quiz_n + 1) * quiz_p)
    quiz_mode_prob = binomial_pmf(quiz_n, quiz_mode_k, quiz_p)

    # Kiểm chứng an toàn số học với n lớn
    large_log_c = log_comb(1000, 500)
    large_binom = binomial_pmf(1000, 500, 0.5)

    # Phân phối Siêu bội minh họa
    hyper_prob = hypergeom_pmf(20, 7, 5, 2)

    return {
        "c_10_3": c_10_3,
        "p_10_3": p_10_3,
        "binom_4_2_05": binom_4_2,
        "quiz_n": quiz_n,
        "quiz_p": quiz_p,
        "quiz_mode_k": quiz_mode_k,
        "quiz_mode_prob": quiz_mode_prob,
        "large_log_comb_1000_500": large_log_c,
        "large_binom_1000_500_05": large_binom,
        "hypergeom_20_7_5_2": hyper_prob,
    }


def solve_bayes_workshops(
    n_samples: int = 1_000_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Giải đề mẫu Bayes 3 phân xưởng và đối chiếu bằng mô phỏng Monte Carlo.

    Công thức toán học
    ------------------
    Với ``priors = [0.3, 0.5, 0.2]`` và ``likelihoods = [0.02, 0.03, 0.05]``:

    .. math::
        P(B) = \sum_{i=1}^{3} P(A_i) P(B \mid A_i),
        \qquad
        P(A_i \mid B) = \frac{P(A_i) P(B \mid A_i)}{P(B)}

    Parameters
    ----------
    n_samples : int, optional
        Số lượng mẫu mô phỏng Monte Carlo (``n_samples > 0``). Mặc định ``1_000_000``.
    seed : int, optional
        Hạt giống cố định cho ``np.random.default_rng(seed)``. Mặc định ``42``.

    Returns
    -------
    dict[str, Any]
        Kết quả giải tích, kết quả Monte Carlo, sai số tuyệt đối và chỉ số
        phân xưởng có xác suất hậu nghiệm cao nhất (đánh số từ 1).

    Raises
    ------
    ValueError
        Nếu ``n_samples <= 0`` hoặc ``seed < 0``.

    Complexity
    ----------
    Thời gian: :math:`O(N)` theo số mẫu mô phỏng ``n_samples``.
    """
    priors = np.array([0.3, 0.5, 0.2], dtype=np.float64)
    likelihoods = np.array([0.02, 0.03, 0.05], dtype=np.float64)

    p_b, posteriors = bayes_theorem(priors, likelihoods)
    p_b_mc, posteriors_mc = monte_carlo_bayes(
        priors, likelihoods, n_samples=n_samples, seed=seed
    )

    most_likely_workshop = int(np.argmax(posteriors)) + 1
    abs_err_pb = float(abs(p_b_mc - p_b))
    max_abs_err_post = float(np.max(np.abs(posteriors_mc - posteriors)))

    return {
        "priors": priors,
        "likelihoods": likelihoods,
        "p_b": p_b,
        "posteriors": posteriors,
        "most_likely_workshop": most_likely_workshop,
        "n_samples": n_samples,
        "p_b_mc": p_b_mc,
        "posteriors_mc": posteriors_mc,
        "abs_err_pb": abs_err_pb,
        "max_abs_err_post": max_abs_err_post,
    }


def solve_bayes_4_machines_convergence(
    sample_sizes: tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000),
    seed: int = 42,
) -> dict[str, Any]:
    """Giải đề tự đặt 4 máy sản xuất và theo dõi hội tụ Monte Carlo theo O(1/sqrt(N)).

    Công thức toán học
    ------------------
    Với ``priors = [0.2, 0.3, 0.35, 0.15]`` và ``likelihoods = [0.01, 0.02, 0.04, 0.05]``:
    so sánh nghiệm giải tích từ ``bayes_theorem`` với ước lượng tần suất từ
    ``monte_carlo_bayes`` trên dãy kích thước mẫu tăng dần ``sample_sizes``.

    Parameters
    ----------
    sample_sizes : tuple[int, ...], optional
        Dãy các cỡ mẫu dương để đo tốc độ hội tụ.
    seed : int, optional
        Hạt giống cố định. Mặc định ``42``.

    Returns
    -------
    dict[str, Any]
        Nghiệm giải tích ``p_b``, ``posteriors``, máy có khả năng gây lỗi cao nhất
        và bảng kết quả hội tụ ``convergence`` theo từng cỡ mẫu ``N``.

    Raises
    ------
    ValueError
        Nếu ``sample_sizes`` rỗng hoặc chứa giá trị ``<= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(\sum N_k)`.
    """
    if len(sample_sizes) == 0:
        raise ValueError("sample_sizes không được rỗng.")

    priors = np.array([0.2, 0.3, 0.35, 0.15], dtype=np.float64)
    likelihoods = np.array([0.01, 0.02, 0.04, 0.05], dtype=np.float64)

    p_b, posteriors = bayes_theorem(priors, likelihoods)
    most_likely_machine = int(np.argmax(posteriors)) + 1

    convergence: list[dict[str, Any]] = []
    for n_val in sample_sizes:
        p_b_mc, post_mc = monte_carlo_bayes(
            priors, likelihoods, n_samples=n_val, seed=seed
        )
        convergence.append(
            {
                "n_samples": int(n_val),
                "p_b_mc": p_b_mc,
                "posteriors_mc": post_mc,
                "abs_err_pb": float(abs(p_b_mc - p_b)),
                "max_abs_err_post": float(np.max(np.abs(post_mc - posteriors))),
                "ref_inv_sqrt_n": float(1.0 / math.sqrt(float(n_val))),
            }
        )

    return {
        "priors": priors,
        "likelihoods": likelihoods,
        "p_b": p_b,
        "posteriors": posteriors,
        "most_likely_machine": most_likely_machine,
        "convergence": convergence,
    }


def _print_all_presets() -> None:
    """In toàn bộ kết quả đề mẫu và đề tự đặt của Bài 1 ra terminal."""
    print("\n================ BÀI 1.1: TỔ HỢP, NHỊ THỨC & SIÊU BỘI ================")
    res_comb = solve_comb_and_bernoulli()
    print(f"C(10, 3) = {res_comb['c_10_3']} | P(10, 3) = {res_comb['p_10_3']}")
    print(f"Nhị thức B(4, 0.5) tại k=2: P(X=2) = {res_comb['binom_4_2_05']:.8f}")
    print(
        f"Đề mẫu Bernoulli trắc nghiệm (n={res_comb['quiz_n']}, p={res_comb['quiz_p']}): "
        f"k_mode = {res_comb['quiz_mode_k']}, "
        f"P(X={res_comb['quiz_mode_k']}) = {res_comb['quiz_mode_prob']:.8f}"
    )
    print(
        f"An toàn số học (n=1000, k=500, p=0.5): "
        f"ln C(1000,500) = {res_comb['large_log_comb_1000_500']:.6f}, "
        f"P(X=500) = {res_comb['large_binom_1000_500_05']:.8f}"
    )
    print(
        f"Siêu bội H(N=20, K=7, n=5) tại k=2: "
        f"P(X=2) = {res_comb['hypergeom_20_7_5_2']:.8f}"
    )

    print("\n=========== BÀI 1.2: ĐỀ MẪU BAYES 3 PHÂN XƯỞNG + MONTE CARLO ===========")
    res_ws = solve_bayes_workshops(n_samples=1_000_000, seed=42)
    print(f"Giải tích:    P(B) = {res_ws['p_b']:.8f}")
    print(f"              P(A_i | B) = {np.round(res_ws['posteriors'], 8)}")
    print(
        f"              Phân xưởng có khả năng cao nhất: "
        f"Phân xưởng {res_ws['most_likely_workshop']}"
    )
    print(
        f"Monte Carlo (N={res_ws['n_samples']:,}): "
        f"P_hat(B) = {res_ws['p_b_mc']:.8f} (|err| = {res_ws['abs_err_pb']:.2e})"
    )
    print(
        f"              P_hat(A_i | B) = {np.round(res_ws['posteriors_mc'], 8)} "
        f"(max|err| = {res_ws['max_abs_err_post']:.2e})"
    )

    print("\n========= BÀI 1.3: ĐỀ TỰ ĐẶT 4 MÁY SẢN XUẤT & HỘI TỤ O(1/sqrt(N)) =========")
    res_4m = solve_bayes_4_machines_convergence(seed=42)
    print(f"Giải tích: P(B) = {res_4m['p_b']:.8f}")
    print(f"           P(A_i | B) = {np.round(res_4m['posteriors'], 8)}")
    print(f"           Máy có khả năng gây lỗi cao nhất: Máy {res_4m['most_likely_machine']}")
    print(
        f"{'N':>10} | {'P_hat(B)':>10} | {'|err P(B)|':>11} | "
        f"{'max|err post|':>13} | {'1/sqrt(N)':>10}"
    )
    print("-" * 66)
    for row in res_4m["convergence"]:
        print(
            f"{row['n_samples']:>10,d} | {row['p_b_mc']:>10.6f} | "
            f"{row['abs_err_pb']:>11.2e} | {row['max_abs_err_post']:>13.2e} | "
            f"{row['ref_inv_sqrt_n']:>10.2e}"
        )


def _run_custom_comb_cli() -> None:
    """Cho phép người dùng nhập tay bài toán Tổ hợp / Chỉnh hợp / Nhị thức."""
    print("\n--- TỰ NHẬP TỔ HỢP / CHỈNH HỢP / NHỊ THỨC ---")
    try:
        n = int(input("Nhập n (số nguyên >= 0): ").strip())
        k = int(input("Nhập k (0 <= k <= n): ").strip())
        p = float(input("Nhập xác suất p trong [0, 1]: ").strip())
        print(f"C({n}, {k}) = {safe_comb(n, k)}")
        print(f"P({n}, {k}) = {safe_perm(n, k)}")
        print(f"ln C({n}, {k}) = {log_comb(n, k):.8f}")
        print(f"Binomial PMF P(X={k}) = {binomial_pmf(n, k, p):.10f}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def _run_custom_bayes_cli() -> None:
    """Cho phép người dùng nhập tay bài toán Bayes + Monte Carlo."""
    print("\n--- TỰ NHẬP BÀI TOÁN BAYES + MONTE CARLO ---")
    try:
        priors_raw = input(
            "Nhập vector priors (cách nhau bởi dấu cách, tổng = 1): "
        ).strip().split()
        lik_raw = input(
            "Nhập vector likelihoods (cùng số phần tử, trong [0, 1]): "
        ).strip().split()
        n_samples = int(
            input("Nhập số mẫu Monte Carlo N (mặc định 100000): ").strip() or "100000"
        )
        seed = int(input("Nhập seed (mặc định 42): ").strip() or "42")

        priors = np.array([float(v) for v in priors_raw], dtype=np.float64)
        likelihoods = np.array([float(v) for v in lik_raw], dtype=np.float64)

        p_b, post = bayes_theorem(priors, likelihoods)
        p_b_mc, post_mc = monte_carlo_bayes(
            priors, likelihoods, n_samples=n_samples, seed=seed
        )

        print(f"\nGiải tích:   P(B) = {p_b:.8f} | P(A_i|B) = {np.round(post, 8)}")
        print(f"Monte Carlo: P(B) = {p_b_mc:.8f} | P(A_i|B) = {np.round(post_mc, 8)}")
        print(f"Nhánh có xác suất hậu nghiệm cao nhất: A_{int(np.argmax(post)) + 1}")
    except ValueError as err:
        print(f"[Lỗi đầu vào] {err}")


def main() -> None:
    """Menu điều phối chính cho Bài 1 (Chương 4)."""
    print("=== CHƯƠNG 4 - BÀI 1: TỔ HỢP AN TOÀN, BAYES & MONTE CARLO ===")
    print("  1. Chạy toàn bộ đề mẫu & đề tự đặt theo spec.md (mặc định)")
    print("  2. Tự nhập bài toán Tổ hợp / Chỉnh hợp / Nhị thức")
    print("  3. Tự nhập bài toán Định lý Bayes + Monte Carlo")

    choice = input("Chọn chế độ (1/2/3, mặc định 1): ").strip() or "1"
    if choice == "2":
        _run_custom_comb_cli()
    elif choice == "3":
        _run_custom_bayes_cli()
    else:
        _print_all_presets()


if __name__ == "__main__":
    main()
