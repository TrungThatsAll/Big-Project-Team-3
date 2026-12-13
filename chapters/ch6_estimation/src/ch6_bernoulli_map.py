"""
Chương 6 – Bài 6.4: Ước lượng MAP cho Bernoulli với tiên nghiệm Beta

Bài toán:
    Cho mẫu nhị phân y₁..yₙ ∈ {0,1}, mô hình yᵢ ~ Bernoulli(p),
    tiên nghiệm p ~ Beta(α, β).

    1. Hậu nghiệm: p | y ~ Beta(α + s, β + n - s), s = Σ yᵢ.
    2. Trung bình hậu nghiệm: α' / (α' + β').
    3. MAP (mode hậu nghiệm):
         (α' - 1) / (α' + β' - 2)   nếu α' > 1 và β' > 1
         0 hoặc 1                   nếu một phía ≤ 1
         0.5                        nếu cả hai ≤ 1 (mode không xác định)
    4. Khoảng tin cậy hậu nghiệm (credible interval) từ phân vị Beta.

Tuân thủ RULES.md:
  - Không dùng np.var, np.cov, scipy.stats.t.interval, scipy.stats.norm.fit
  - Được phép scipy.stats.beta.ppf cho phân vị Beta
  - Luôn kiểm tra ndim/len; không mutate đầu vào
"""

import numpy as np
from scipy.stats import beta as beta_dist


def _as_binary(y: np.ndarray, name: str = "y") -> np.ndarray:
    """Kiểm tra nhãn nhị phân 1D; O(n)."""
    raw = np.asarray(y)
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng nhị phân 0/1.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{name} chỉ được chứa giá trị 0 hoặc 1.")
    return arr


def _check_beta_params(alpha: float, beta: float) -> tuple[float, float]:
    """Kiểm tra α, β > 0 hữu hạn; O(1)."""
    try:
        a = float(alpha)
        b = float(beta)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha và beta phải là số thực.") from exc
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError(f"alpha phải hữu hạn và > 0, nhận {a}.")
    if not np.isfinite(b) or b <= 0.0:
        raise ValueError(f"beta phải hữu hạn và > 0, nhận {b}.")
    return a, b


def bernoulli_map(
    y: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict:
    """Ước lượng MAP và trung bình hậu nghiệm cho Bernoulli + Beta prior.

    Parameters
    ----------
    y : np.ndarray, shape (n,)
        Nhãn nhị phân 0/1.
    alpha, beta : float
        Tham số tiên nghiệm Beta(α, β), α, β > 0.

    Returns
    -------
    dict
        ``n``, ``successes``, ``alpha_post``, ``beta_post``,
        ``posterior_mean``, ``map``.

    Raises
    ------
    ValueError
        Nếu y không nhị phân/rỗng hoặc α, β không dương hữu hạn.

    Complexity
    ----------
    O(n).
    """
    y_arr = _as_binary(y)
    a, b = _check_beta_params(alpha, beta)

    n = int(y_arr.size)
    successes = int(np.sum(y_arr))
    a_post = a + successes
    b_post = b + (n - successes)

    posterior_mean = a_post / (a_post + b_post)
    if a_post > 1.0 and b_post > 1.0:
        map_val = (a_post - 1.0) / (a_post + b_post - 2.0)
    elif a_post <= 1.0 and b_post <= 1.0:
        map_val = 0.5
    elif a_post <= 1.0:
        map_val = 0.0
    else:
        map_val = 1.0

    return {
        "n": n,
        "successes": successes,
        "alpha_post": a_post,
        "beta_post": b_post,
        "posterior_mean": float(posterior_mean),
        "map": float(map_val),
    }


def bernoulli_credible_interval(
    y: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Khoảng tin cậy hậu nghiệm (credible interval) cho p.

    Công thức: [Beta.ppf((1-c)/2; α', β'), Beta.ppf((1+c)/2; α', β')].

    Parameters
    ----------
    y : np.ndarray, shape (n,)
        Nhãn nhị phân 0/1.
    alpha, beta : float
        Tham số tiên nghiệm Beta(α, β), α, β > 0.
    confidence : float
        Mức tin cậy trong (0,1).

    Returns
    -------
    tuple[float, float]
        (cận dưới, cận trên) trong [0,1].

    Raises
    ------
    ValueError
        Nếu y không nhị phân, α/β không dương hoặc confidence ngoài (0,1).

    Complexity
    ----------
    O(n).
    """
    try:
        conf = float(confidence)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"confidence phải là số thực, nhận {confidence!r}.") from exc
    if not (0.0 < conf < 1.0):
        raise ValueError(f"confidence phải trong (0,1), nhận {conf}.")

    stats = bernoulli_map(y, alpha=alpha, beta=beta)
    a_post = stats["alpha_post"]
    b_post = stats["beta_post"]
    tail = (1.0 - conf) / 2.0
    lower = float(beta_dist.ppf(tail, a_post, b_post))
    upper = float(beta_dist.ppf(1.0 - tail, a_post, b_post))
    return (lower, upper)


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    y = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 1], dtype=float)
    alpha, beta = 2.0, 3.0

    stats = bernoulli_map(y, alpha=alpha, beta=beta)
    lower, upper = bernoulli_credible_interval(
        y, alpha=alpha, beta=beta, confidence=0.95
    )

    print("=" * 60)
    print("Chương 6 – Bài 6.4: MAP Bernoulli + tiên nghiệm Beta")
    print("=" * 60)
    print(f"\nn = {stats['n']}, successes = {stats['successes']}")
    print(f"α' = {stats['alpha_post']:.1f}, β' = {stats['beta_post']:.1f}")
    print(f"Trung bình hậu nghiệm = {stats['posterior_mean']:.6f}")
    print(f"MAP = {stats['map']:.6f}")
    print(f"Credible interval 95% = [{lower:.4f}, {upper:.4f}]")
