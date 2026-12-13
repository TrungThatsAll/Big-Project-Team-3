"""
Chương 6 – Bài 6.3: Ước lượng MLE cho phân phối Poisson

Bài toán:
    Cho mẫu đếm x₁..xₙ ~ Poisson(λ) độc lập.
    1. Ước lượng hợp lý cực đại: λ̂ = x̄.
    2. Thông tin Fisher: I(λ) = n/λ; sai số chuẩn SE(λ̂) = sqrt(λ̂/n).
    3. Khoảng tin cậy Wald: λ̂ ± z_{1-α/2} · SE.

Công thức:
    ℓ(λ) = Σ (xᵢ log λ - λ - log xᵢ!)
    dℓ/dλ = Σ xᵢ / λ - n = 0  →  λ̂ = (1/n) Σ xᵢ
    Var(λ̂) ≈ λ/n  (theo xấp xỉ Fisher)

Tuân thủ RULES.md:
  - Không dùng np.var, np.cov, np.polyfit, np.linalg.lstsq, scipy.stats.t.interval
  - Được phép scipy.stats.norm.ppf cho phân vị chuẩn (RULES không cấm)
  - Luôn kiểm tra ndim/len; không mutate đầu vào
"""

import numpy as np
from scipy.stats import norm


def _as_counts(x: np.ndarray, name: str = "x") -> np.ndarray:
    """Kiểm tra mẫu đếm: 1D, hữu hạn, không âm, nguyên; O(n)."""
    raw = np.asarray(x)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận ndim={arr.ndim}.")
    if arr.size < 2:
        raise ValueError(f"Cần ít nhất 2 quan sát, nhận n={arr.size}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    if np.any(arr < 0):
        raise ValueError(f"{name} phải không âm (số đếm).")
    if not np.allclose(arr, np.round(arr), atol=1e-9, rtol=0.0):
        raise ValueError(f"{name} phải là số đếm nguyên.")
    return arr


def _check_confidence(confidence: float) -> float:
    """Chuẩn hóa và kiểm tra mức tin cậy trong (0,1); O(1)."""
    try:
        conf = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence phải là số thực, nhận {confidence!r}.") from exc
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence phải trong (0,1), nhận {conf}.")
    return conf


def poisson_mle(x: np.ndarray) -> float:
    """Ước lượng MLE của λ cho mẫu đếm Poisson.

    Công thức: λ̂ = (1/n) Σ xᵢ.

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Mẫu đếm không âm, nguyên, n ≥ 2.

    Returns
    -------
    float
        λ̂ ≥ 0.

    Raises
    ------
    ValueError
        Nếu x không 1D, có NaN, âm, không nguyên hoặc n < 2.

    Complexity
    ----------
    O(n).
    """
    x_arr = _as_counts(x)
    return float(np.sum(x_arr) / x_arr.size)


def poisson_fisher_information(lam: float, n: int) -> float:
    """Thông tin Fisher của mẫu Poisson: I(λ) = n/λ.

    Parameters
    ----------
    lam : float
        Tham số λ > 0.
    n : int
        Số quan sát, n ≥ 1.

    Returns
    -------
    float
        I(λ) > 0.

    Raises
    ------
    ValueError
        Nếu λ ≤ 0/không hữu hạn hoặc n < 1.

    Complexity
    ----------
    O(1).
    """
    try:
        lam_f = float(lam)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"lam phải là số thực, nhận {lam!r}.") from exc
    if not np.isfinite(lam_f) or lam_f <= 0.0:
        raise ValueError(f"lam phải hữu hạn và > 0, nhận {lam_f}.")
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError(f"n phải là số nguyên >= 1, nhận {n!r}.")
    return float(n) / lam_f


def poisson_wald_ci(
    x: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Khoảng tin cậy Wald cho λ dựa trên xấp xỉ chuẩn của λ̂.

    Công thức:
        SE = sqrt(λ̂/n),  CI = [max(0, λ̂ - z·SE), λ̂ + z·SE],
        z = Φ⁻¹(1 - (1-confidence)/2).

    Parameters
    ----------
    x : np.ndarray, shape (n,)
        Mẫu đếm Poisson.
    confidence : float
        Mức tin cậy trong (0,1).

    Returns
    -------
    tuple[float, float]
        (cận dưới, cận trên); cận dưới được kẹp về 0.

    Raises
    ------
    ValueError
        Nếu x không hợp lệ, confidence ngoài (0,1), hoặc λ̂ = 0
        (khi đó SE = 0 và khoảng Wald không xác định).

    Complexity
    ----------
    O(n).
    """
    conf = _check_confidence(confidence)
    x_arr = _as_counts(x)
    lam_hat = float(np.sum(x_arr) / x_arr.size)
    if lam_hat <= 0.0:
        raise ValueError("λ̂ = 0 nên khoảng tin cậy Wald không xác định.")

    se = float(np.sqrt(lam_hat / x_arr.size))
    z = float(norm.ppf(0.5 + conf / 2.0))
    lower = max(0.0, lam_hat - z * se)
    upper = lam_hat + z * se
    return (lower, upper)


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    x = np.array([0, 1, 2, 2, 3, 4, 5, 3, 2, 1, 0, 2, 3, 4, 1], dtype=float)
    lam_hat = poisson_mle(x)
    fisher = poisson_fisher_information(lam_hat, x.size)
    lower, upper = poisson_wald_ci(x, confidence=0.95)

    print("=" * 60)
    print("Chương 6 – Bài 6.3: MLE cho phân phối Poisson")
    print("=" * 60)
    print(f"\nn = {x.size}, x̄ = {lam_hat:.6f}")
    print(f"I(λ̂) = {fisher:.6f}, SE = {np.sqrt(lam_hat / x.size):.6f}")
    print(f"CI 95% (Wald): [{lower:.4f}, {upper:.4f}]")
