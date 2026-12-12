"""
Chương 6 – Bài 6.1: Khoảng tin cậy và Độ phủ thực nghiệm (Monte Carlo)

Bài toán: Mô phỏng M=1000 lần lấy mẫu n=40 từ N(μ=10, σ²=9),
          xây dựng CI 95% cho μ (phương sai chưa biết) và đo độ phủ thực nghiệm.

Công thức:
    X̄ = (1/n) Σ Xᵢ
    S'² = Σ(Xᵢ - X̄)² / (n-1)          [phương sai mẫu hiệu chỉnh, không chệch]
    CI_{1-α} = [X̄ - t_{1-α/2, n-1} · S'/√n,
                X̄ + t_{1-α/2, n-1} · S'/√n]

Tuân thủ RULES.md:
  - Tự cài đặt X̄ và S'² (không dùng np.mean, np.var)
  - Được phép dùng scipy.stats.t.ppf để lấy phân vị phân phối Student
  - Luôn kiểm tra ndim, len; không mutate đầu vào
"""

import numpy as np
from scipy.stats import t


def _as_1d_finite(x: np.ndarray, name: str = "x") -> np.ndarray:
    """Kiểm tra mảng thực 1D hữu hạn và trả bản sao float64; O(n)."""
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1 chiều, nhận ndim={arr.ndim}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


# ---------------------------------------------------------------------------
# Hàm 1: Đặc trưng mẫu cơ bản
# ---------------------------------------------------------------------------

def sample_mean_and_unbiased_var(x: np.ndarray) -> tuple[float, float]:
    """Tính trung bình mẫu và phương sai mẫu hiệu chỉnh (ddof=1) từ đầu.

    Công thức:
        X̄  = (1/n) Σ xᵢ
        S'² = Σ(xᵢ - X̄)² / (n-1)

    Args:
        x (np.ndarray): Mảng 1 chiều, ít nhất 2 phần tử.

    Returns:
        tuple[float, float]: (X̄, S'²)

    Raises:
        ValueError: Nếu x không 1 chiều hoặc có ít hơn 2 phần tử.
    """
    x_f = _as_1d_finite(x)
    if x_f.size < 2:
        raise ValueError(f"Cần ít nhất 2 phần tử, nhận len={x_f.size}.")

    n = len(x_f)
    mean_val = float(np.sum(x_f) / n)
    var_val = float(np.sum((x_f - mean_val) ** 2) / (n - 1))
    return mean_val, var_val


# ---------------------------------------------------------------------------
# Hàm 2: Xây dựng khoảng tin cậy
# ---------------------------------------------------------------------------

def confidence_interval_mean(
    x: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Xây dựng khoảng tin cậy (1-α)×100% cho kỳ vọng μ (phương sai chưa biết).

    Dùng phân phối Student t_{n-1} vì σ² chưa biết.
    Công thức: CI = [X̄ ± t_{1-α/2, n-1} · S'/√n]

    Args:
        x (np.ndarray): Mảng mẫu 1 chiều.
        confidence (float): Mức tin cậy, mặc định 0.95.

    Returns:
        tuple[float, float]: (cận dưới, cận trên) của khoảng tin cậy.

    Raises:
        ValueError: Nếu confidence không trong (0, 1).
    """
    try:
        conf = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence phải là số thực, nhận {confidence!r}.") from exc
    if not (0.0 < conf < 1.0):
        raise ValueError(f"Mức tin cậy phải trong (0,1), nhận {conf}.")

    x_f = _as_1d_finite(x)
    n = x_f.size
    mean_val, var_val = sample_mean_and_unbiased_var(x_f)
    std_err = float(np.sqrt(var_val / n))

    alpha = 1.0 - conf
    t_crit = float(t.ppf(1.0 - alpha / 2.0, df=n - 1))
    margin = t_crit * std_err

    return (mean_val - margin, mean_val + margin)


# ---------------------------------------------------------------------------
# Hàm 3: Mô phỏng Monte Carlo – Độ phủ thực nghiệm
# ---------------------------------------------------------------------------

def simulate_ci_coverage(
    true_mu: float = 10.0,
    true_sigma: float = 3.0,
    n: int = 40,
    M: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> float:
    """Mô phỏng Monte Carlo để đo độ phủ thực nghiệm của CI.

    Lặp M lần:
        1. Lấy mẫu n quan sát từ N(true_mu, true_sigma²).
        2. Tính CI_{1-α} cho mẫu đó.
        3. Kiểm tra CI có chứa true_mu không.
    Độ phủ = (số lần CI chứa true_mu) / M.

    Kỳ vọng lý thuyết: độ phủ ≈ confidence ± 1.96·√(p(1-p)/M).

    Args:
        true_mu (float): Tham số kỳ vọng thực.
        true_sigma (float): Độ lệch chuẩn thực.
        n (int): Kích thước mỗi mẫu.
        M (int): Số lần lặp Monte Carlo.
        confidence (float): Mức tin cậy.
        seed (int): Hạt giống sinh số ngẫu nhiên.

    Returns:
        float: Độ phủ thực nghiệm trong [0, 1].

    Raises:
        ValueError: Nếu n < 2, M < 1, confidence ngoài (0,1),
            true_sigma <= 0 hoặc tham số không hữu hạn.
    """
    if not np.isfinite(true_mu):
        raise ValueError(f"true_mu phải hữu hạn, nhận {true_mu}.")
    if not np.isfinite(true_sigma) or true_sigma <= 0.0:
        raise ValueError(f"true_sigma phải hữu hạn và > 0, nhận {true_sigma}.")
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 2:
        raise ValueError(f"n phải là số nguyên >= 2, nhận {n!r}.")
    if not isinstance(M, (int, np.integer)) or isinstance(M, bool) or M < 1:
        raise ValueError(f"M phải là số nguyên >= 1, nhận {M!r}.")
    if not (0.0 < float(confidence) < 1.0):
        raise ValueError(f"confidence phải trong (0,1), nhận {confidence}.")

    rng = np.random.default_rng(seed)
    covered = 0

    for _ in range(M):
        sample = rng.normal(loc=true_mu, scale=true_sigma, size=n)
        lower, upper = confidence_interval_mean(sample, confidence=confidence)
        if lower <= true_mu <= upper:
            covered += 1

    return covered / M


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(2024)
    sample = rng.normal(10.0, 3.0, size=40)

    mean_val, var_val = sample_mean_and_unbiased_var(sample)
    lower, upper = confidence_interval_mean(sample, confidence=0.95)
    coverage = simulate_ci_coverage(
        true_mu=10.0, true_sigma=3.0, n=40, M=1000, confidence=0.95
    )

    print("=" * 60)
    print("Chương 6 – Bài 6.1: Khoảng tin cậy & Độ phủ Monte Carlo")
    print("=" * 60)
    print(f"\nMẫu kích thước n=40 từ N(μ=10, σ²=9):")
    print(f"  X̄   = {mean_val:.6f}   (np.mean = {sample.mean():.6f})")
    print(f"  S'² = {var_val:.6f}")
    print(f"\nKhoảng tin cậy 95%: [{lower:.4f},  {upper:.4f}]")
    print(f"  Chứa μ=10: {lower <= 10.0 <= upper}")
    print(f"\nĐộ phủ thực nghiệm (M=1000 lần lặp): {coverage:.4f}")
    print(f"  Khoảng lý thuyết [0.9365, 0.9635] ≈ 0.95 ± 1.96·√(0.95·0.05/1000)")
