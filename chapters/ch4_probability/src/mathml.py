"""Thư viện Toán học cho Máy học (mathml) - Chương 4: Tổ hợp và Xác suất.

Cung cấp các hàm tự cài đặt an toàn số học cho toàn bộ 3 bài của Chương 4:
- Bài 1: Tổ hợp/chỉnh hợp an toàn số học, phân phối Nhị thức & Siêu bội,
  định lý Bayes và mô phỏng Monte Carlo.
- Bài 2: Các phân phối cơ bản (Poisson, Chuẩn, Đều, Mũ), sinh mẫu biến đổi ngược,
  bất đẳng thức Markov/Chebyshev, phân tích biến ngẫu nhiên 1D-2D và tối ưu
  danh mục phương sai tối thiểu.
- Bài 3: Phân rã Cholesky tự cài, sinh mẫu Chuẩn nhiều chiều (Box-Muller),
  ước lượng tham số mẫu (trung bình, hiệp phương sai hiệu chỉnh) và bộ phân loại
  Categorical Naive Bayes có làm trơn Laplace (ổn định log-sum-exp).

Tuân thủ nghiêm ngặt RULES.md và spec.md Chương 4 (không dùng hàm giải sẵn bị cấm).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_TOL: float = 1e-12


# ============================================================================
# HÀM HỖ TRỢ KIỂM TRA ĐẦU VÀO (VALIDATION HELPERS)
# ============================================================================


def _validate_nonneg_int(val: Any, name: str) -> int:
    """Kiểm tra một giá trị là số nguyên không âm (loại trừ kiểu bool)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Tham số {name} phải là số nguyên, nhận được {type(val).__name__}.")
    ival = int(val)
    if ival < 0:
        raise ValueError(f"Tham số {name} phải >= 0, nhận được {ival}.")
    return ival


def _validate_pos_int(val: Any, name: str) -> int:
    """Kiểm tra một giá trị là số nguyên dương (loại trừ kiểu bool)."""
    ival = _validate_nonneg_int(val, name)
    if ival <= 0:
        raise ValueError(f"Tham số {name} phải > 0, nhận được {ival}.")
    return ival


def _validate_finite_float(val: Any, name: str) -> float:
    """Kiểm tra một giá trị là số thực hữu hạn (loại trừ kiểu bool và số phức)."""
    if isinstance(val, (bool, np.bool_)) or np.iscomplexobj(val):
        raise ValueError(f"Tham số {name} phải là số thực hữu hạn.")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Tham số {name} phải là số thực hợp lệ.") from exc
    if not math.isfinite(fval):
        raise ValueError(f"Tham số {name} phải hữu hạn (không phải NaN hoặc inf).")
    return fval


def _as_real_array_copy(arr: Any, name: str, expected_ndim: int | None = None) -> np.ndarray:
    """Chuyển đổi sang bản sao np.float64 (copy=True), kiểm tra hữu hạn và số chiều."""
    raw = np.asarray(arr)
    if np.iscomplexobj(raw):
        raise ValueError(f"Mảng {name} không được chứa số phức.")
    try:
        out = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Mảng {name} phải chứa giá trị số thực hợp lệ.") from exc
    if expected_ndim is not None and out.ndim != expected_ndim:
        raise ValueError(
            f"Mảng {name} phải có ndim == {expected_ndim}, "
            f"nhận được ndim == {out.ndim} (shape={out.shape})."
        )
    if out.size == 0:
        raise ValueError(f"Mảng {name} không được rỗng.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Mảng {name} chứa giá trị NaN hoặc inf.")
    return out


def _validate_prob_vector(probs: Any, name: str, tol: float = DEFAULT_TOL) -> np.ndarray:
    """Kiểm tra vector phân phối xác suất 1D không âm có tổng bằng 1 trong dung sai tol."""
    p = _as_real_array_copy(probs, name, expected_ndim=1)
    if np.any(p < -tol):
        raise ValueError(f"Vector xác suất {name} không được chứa giá trị âm.")
    p = np.where(p < 0.0, 0.0, p)
    total = float(np.sum(p))
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"Tổng xác suất của {name} phải bằng 1 trong dung sai {tol}, "
            f"nhận được {total:.15f}."
        )
    return p


# ============================================================================
# BÀI 1: TỔ HỢP AN TOÀN SỐ HỌC, XÁC SUẤT ĐẦY ĐỦ, BAYES & MONTE CARLO
# ============================================================================


def log_comb(n: int, k: int) -> float:
    """Tính logarit tự nhiên của tổ hợp chập k của n bằng hàm log-gamma.

    Công thức toán học
    ------------------
    .. math::
        \ln C(n, k) = \ln \Gamma(n + 1) - \ln \Gamma(k + 1) - \ln \Gamma(n - k + 1)

    Parameters
    ----------
    n : int
        Tổng số phần tử (``n >= 0``).
    k : int
        Số phần tử được chọn (``0 <= k <= n``).

    Returns
    -------
    float
        Giá trị :math:`\ln C(n, k)` ổn định số học với ``n`` lớn.

    Raises
    ------
    ValueError
        Nếu ``n`` hoặc ``k`` không phải số nguyên không âm, hoặc ``k > n``.

    Complexity
    ----------
    Thời gian: :math:`O(1)`. Không gian: :math:`O(1)`.
    """
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"Cần 0 <= k <= n, nhưng nhận được k={k_int} > n={n_int}.")
    return (
        math.lgamma(n_int + 1)
        - math.lgamma(k_int + 1)
        - math.lgamma(n_int - k_int + 1)
    )


def safe_comb(n: int, k: int) -> int:
    """Tính tổ hợp chập k của n bằng công thức truy hồi nguyên an toàn.

    Công thức toán học
    ------------------
    Đặt :math:`r = \min(k, n - k)`:

    .. math::
        C(n, k) = \prod_{i=1}^{r} \frac{n - r + i}{i}

    Tính tuần tự phép nhân trước, chia nguyên ``//`` sau ở từng bước để không
    gây tràn số dấu phẩy động khi ``n`` lớn.

    Parameters
    ----------
    n : int
        Tổng số phần tử (``n >= 0``).
    k : int
        Số phần tử được chọn (``0 <= k <= n``).

    Returns
    -------
    int
        Giá trị nguyên chính xác của :math:`C(n, k)`.

    Raises
    ------
    ValueError
        Nếu ``n < 0``, ``k < 0`` hoặc ``k > n``.

    Complexity
    ----------
    Thời gian: :math:`O(\min(k, n - k))`. Không gian: :math:`O(1)`.
    """
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"Cần 0 <= k <= n, nhưng nhận được k={k_int} > n={n_int}.")
    r = min(k_int, n_int - k_int)
    result = 1
    for i in range(1, r + 1):
        result = (result * (n_int - r + i)) // i
    return result


def safe_perm(n: int, k: int) -> int:
    """Tính chỉnh hợp chập k của n bằng tích truy hồi nguyên an toàn.

    Công thức toán học
    ------------------
    .. math::
        P(n, k) = \prod_{i=n-k+1}^{n} i

    Parameters
    ----------
    n : int
        Tổng số phần tử (``n >= 0``).
    k : int
        Số phần tử được sắp xếp (``0 <= k <= n``).

    Returns
    -------
    int
        Giá trị nguyên chính xác của :math:`P(n, k)`.

    Raises
    ------
    ValueError
        Nếu ``n < 0``, ``k < 0`` hoặc ``k > n``.

    Complexity
    ----------
    Thời gian: :math:`O(k)`. Không gian: :math:`O(1)`.
    """
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"Cần 0 <= k <= n, nhưng nhận được k={k_int} > n={n_int}.")
    result = 1
    for i in range(n_int - k_int + 1, n_int + 1):
        result *= i
    return result


def binomial_pmf(n: int, k: int, p: float) -> float:
    """Tính hàm khối xác suất (PMF) phân phối Nhị thức trong miền log.

    Công thức toán học
    ------------------
    .. math::
        P(X = k) = \exp\big(\ln C(n, k) + k \ln p + (n - k) \ln(1 - p)\big)

    Xử lý riêng biên ``p = 0`` và ``p = 1`` để tránh :math:`\ln(0)`.

    Parameters
    ----------
    n : int
        Số phép thử độc lập (``n >= 0``).
    k : int
        Số lần thành công (``0 <= k <= n``).
    p : float
        Xác suất thành công mỗi phép thử (``0 <= p <= 1``).

    Returns
    -------
    float
        Xác suất :math:`P(X = k)`.

    Raises
    ------
    ValueError
        Nếu ``n < 0``, ``k < 0``, ``k > n`` hoặc ``p`` ngoài đoạn ``[0, 1]``.

    Complexity
    ----------
    Thời gian: :math:`O(1)`. Không gian: :math:`O(1)`.
    """
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")
    if k_int > n_int:
        raise ValueError(f"Cần 0 <= k <= n, nhưng nhận được k={k_int} > n={n_int}.")
    p_val = _validate_finite_float(p, "p")
    if p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"Xác suất p phải nằm trong [0, 1], nhận được {p_val}.")

    if p_val == 0.0:
        return 1.0 if k_int == 0 else 0.0
    if p_val == 1.0:
        return 1.0 if k_int == n_int else 0.0

    log_prob = (
        log_comb(n_int, k_int)
        + k_int * math.log(p_val)
        + (n_int - k_int) * math.log(1.0 - p_val)
    )
    return float(math.exp(log_prob))


def hypergeom_pmf(N: int, K: int, n: int, k: int) -> float:
    """Tính hàm khối xác suất (PMF) phân phối Siêu bội trong miền log.

    Công thức toán học
    ------------------
    .. math::
        P(X = k) = \exp\big(\ln C(K, k) + \ln C(N - K, n - k) - \ln C(N, n)\big)

    Parameters
    ----------
    N : int
        Kích thước quần thể (``N >= 0``).
    K : int
        Số phần tử thành công trong quần thể (``0 <= K <= N``).
    n : int
        Kích thước mẫu rút không hoàn lại (``0 <= n <= N``).
    k : int
        Số phần tử thành công quan sát được trong mẫu (``0 <= k <= n``).

    Returns
    -------
    float
        Xác suất :math:`P(X = k)`. Trả về ``0.0`` nếu ``k > K`` hoặc ``n - k > N - K``.

    Raises
    ------
    ValueError
        Nếu các tham số nguyên vi phạm ``N >= 0``, ``0 <= K <= N``, ``0 <= n <= N``,
        hoặc ``0 <= k <= n``.

    Complexity
    ----------
    Thời gian: :math:`O(1)`. Không gian: :math:`O(1)`.
    """
    N_int = _validate_nonneg_int(N, "N")
    K_int = _validate_nonneg_int(K, "K")
    n_int = _validate_nonneg_int(n, "n")
    k_int = _validate_nonneg_int(k, "k")

    if K_int > N_int:
        raise ValueError(f"Cần 0 <= K <= N, nhận được K={K_int} > N={N_int}.")
    if n_int > N_int:
        raise ValueError(f"Cần 0 <= n <= N, nhận được n={n_int} > N={N_int}.")
    if k_int > n_int:
        raise ValueError(f"Cần 0 <= k <= n, nhận được k={k_int} > n={n_int}.")

    if k_int > K_int or (n_int - k_int) > (N_int - K_int):
        return 0.0

    log_prob = (
        log_comb(K_int, k_int)
        + log_comb(N_int - K_int, n_int - k_int)
        - log_comb(N_int, n_int)
    )
    return float(math.exp(log_prob))


def bayes_theorem(
    priors: np.ndarray,
    likelihoods: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> tuple[float, np.ndarray]:
    """Tính xác suất đầy đủ P(B) và xác suất hậu nghiệm P(A_i | B) theo định lý Bayes.

    Công thức toán học
    ------------------
    Với hệ đầy đủ các biến cố :math:`A_1, \dots, A_m`:

    .. math::
        P(B) = \sum_{i=1}^{m} P(A_i) P(B \mid A_i),
        \qquad
        P(A_i \mid B) = \frac{P(A_i) P(B \mid A_i)}{P(B)}

    Parameters
    ----------
    priors : np.ndarray
        Vector xác suất tiên nghiệm :math:`P(A_i)`, shape ``(m,)``.
    likelihoods : np.ndarray
        Vector xác suất có điều kiện :math:`P(B \mid A_i)`, shape ``(m,)``.
    tol : float, optional
        Dung sai kiểm tra tổng xác suất bằng 1 và :math:`P(B) > \text{tol}`.

    Returns
    -------
    tuple[float, np.ndarray]
        Gồm ``(p_b, posteriors)``, trong đó ``p_b`` là :math:`P(B)` và
        ``posteriors`` là mảng ``np.float64`` shape ``(m,)``.

    Raises
    ------
    ValueError
        Nếu ``priors`` âm hoặc tổng lệch 1 quá ``tol``, ``likelihoods`` ngoài ``[0, 1]``,
        lệch kích thước giữa ``priors`` và ``likelihoods``, hoặc ``P(B) <= tol``.

    Complexity
    ----------
    Thời gian: :math:`O(m)`. Không gian: :math:`O(m)`.
    """
    tol_val = _validate_finite_float(tol, "tol")
    if tol_val <= 0.0:
        raise ValueError("Dung sai tol phải > 0.")

    p_prior = _validate_prob_vector(priors, "priors", tol=tol_val)
    p_lik = _as_real_array_copy(likelihoods, "likelihoods", expected_ndim=1)

    if p_prior.shape != p_lik.shape:
        raise ValueError(
            f"priors {p_prior.shape} và likelihoods {p_lik.shape} phải cùng kích thước."
        )
    if np.any(p_lik < -tol_val) or np.any(p_lik > 1.0 + tol_val):
        raise ValueError("Mọi phần tử trong likelihoods phải nằm trong đoạn [0, 1].")
    p_lik = np.clip(p_lik, 0.0, 1.0)

    joint = p_prior * p_lik
    p_b = float(np.sum(joint))
    if p_b <= tol_val:
        raise ValueError(
            f"Xác suất toàn phần P(B) = {p_b:.3e} <= tol ({tol_val:.1e}), "
            "không thể tính xác suất hậu nghiệm."
        )
    posteriors = joint / p_b
    return p_b, posteriors


def monte_carlo_bayes(
    priors: np.ndarray,
    likelihoods: np.ndarray,
    n_samples: int,
    seed: int = 42,
    tol: float = DEFAULT_TOL,
) -> tuple[float, np.ndarray]:
    """Ước lượng P(B) và P(A_i | B) bằng mô phỏng tần suất Monte Carlo từ U(0, 1).

    Công thức toán học
    ------------------
    Sinh độc lập :math:`N` mẫu: chọn nhánh :math:`A_i` theo phân phối rời rạc
    tích lũy của ``priors`` từ :math:`U_1 \sim U(0, 1)`, sau đó sự kiện :math:`B`
    xảy ra khi :math:`U_2 < P(B \mid A_i)`. Khi đó:

    .. math::
        \hat{P}(B) = \frac{N_B}{N}, \qquad
        \hat{P}(A_i \mid B) = \frac{N_{A_i \cap B}}{N_B}

    Parameters
    ----------
    priors : np.ndarray
        Vector xác suất tiên nghiệm, shape ``(m,)``.
    likelihoods : np.ndarray
        Vector xác suất có điều kiện, shape ``(m,)``.
    n_samples : int
        Số lượng mẫu mô phỏng (``n_samples > 0``).
    seed : int, optional
        Hạt giống cố định cho ``np.random.default_rng(seed)``.
    tol : float, optional
        Dung sai kiểm tra đầu vào.

    Returns
    -------
    tuple[float, np.ndarray]
        Gồm ``(p_b_est, posteriors_est)`` với ``posteriors_est`` shape ``(m,)``.

    Raises
    ------
    ValueError
        Nếu đầu vào không hợp lệ, ``n_samples <= 0``, hoặc không có mẫu nào xảy ra B.

    Complexity
    ----------
    Thời gian: :math:`O(N \log m)`. Không gian: :math:`O(N + m)`.
    """
    # Kiểm tra hợp lệ đầu vào bằng đúng chuẩn của bayes_theorem
    _, _ = bayes_theorem(priors, likelihoods, tol=tol)
    n_int = _validate_pos_int(n_samples, "n_samples")
    seed_int = _validate_nonneg_int(seed, "seed")

    p_prior = _as_real_array_copy(priors, "priors", expected_ndim=1)
    p_lik = np.clip(_as_real_array_copy(likelihoods, "likelihoods", expected_ndim=1), 0.0, 1.0)
    m = p_prior.shape[0]

    cdf = np.cumsum(p_prior)
    cdf[-1] = 1.0

    rng = np.random.default_rng(seed_int)
    u_class = rng.random(n_int)
    classes = np.searchsorted(cdf, u_class, side="right")
    classes = np.minimum(classes, m - 1)

    u_event = rng.random(n_int)
    event_b = u_event < p_lik[classes]

    b_count = int(np.sum(event_b))
    if b_count == 0:
        raise ValueError(
            "Không có mẫu nào xuất hiện biến cố B trong mô phỏng; "
            "hãy tăng n_samples."
        )

    p_b_est = float(b_count / n_int)
    posteriors_est = np.zeros(m, dtype=np.float64)
    b_classes = classes[event_b]
    for i in range(m):
        posteriors_est[i] = float(np.sum(b_classes == i)) / b_count

    return p_b_est, posteriors_est


# ============================================================================
# BÀI 2: PHÂN PHỐI, SINH MẪU, BẤT ĐẲNG THỨC & VECTOR NGẪU NHIÊN 1D-2D
# ============================================================================


def poisson_pmf(k: int | np.ndarray, lam: float) -> float | np.ndarray:
    """Tính hàm khối xác suất (PMF) phân phối Poisson trong miền log.

    Công thức toán học
    ------------------
    .. math::
        P(X = k) = \exp\big(k \ln \lambda - \lambda - \ln \Gamma(k + 1)\big),
        \quad k \in \{0, 1, 2, \dots\},\; \lambda > 0

    Parameters
    ----------
    k : int | np.ndarray
        Giá trị (hoặc mảng các giá trị) số nguyên không âm.
    lam : float
        Tham số cường độ :math:`\lambda > 0`.

    Returns
    -------
    float | np.ndarray
        ``float`` nếu ``k`` là vô hướng, ngược lại ``np.ndarray`` cùng shape với ``k``.

    Raises
    ------
    ValueError
        Nếu ``lam <= 0`` hoặc bất kỳ phần tử nào của ``k`` không phải số nguyên không âm.

    Complexity
    ----------
    Thời gian: :math:`O(|k|)`. Không gian: :math:`O(|k|)`.
    """
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam_val}.")

    is_scalar = np.ndim(k) == 0
    if is_scalar:
        k_int = _validate_nonneg_int(k, "k")
        return float(math.exp(k_int * math.log(lam_val) - lam_val - math.lgamma(k_int + 1)))

    raw = np.asarray(k)
    if np.iscomplexobj(raw) or raw.dtype == bool:
        raise ValueError("Mảng k phải chứa các số nguyên không âm.")
    k_arr = np.array(raw, dtype=np.float64, copy=True)
    if k_arr.size == 0 or not np.all(np.isfinite(k_arr)):
        raise ValueError("Mảng k không được rỗng hoặc chứa NaN/inf.")
    if np.any(k_arr < 0.0) or not np.all(k_arr == np.floor(k_arr)):
        raise ValueError("Mọi phần tử trong k phải là số nguyên không âm.")

    log_lam = math.log(lam_val)
    out = np.empty_like(k_arr, dtype=np.float64)
    flat_k = k_arr.ravel()
    flat_out = out.ravel()
    for idx in range(flat_k.size):
        ki = int(flat_k[idx])
        flat_out[idx] = math.exp(ki * log_lam - lam_val - math.lgamma(ki + 1))
    return out


def normal_pdf(
    x: float | np.ndarray,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> float | np.ndarray:
    """Tính hàm mật độ xác suất (PDF) của phân phối Chuẩn N(mu, sigma^2).

    Công thức toán học
    ------------------
    .. math::
        f(x) = \frac{1}{\sigma\sqrt{2\pi}}
        \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính mật độ.
    mu : float, optional
        Kỳ vọng :math:`\mu`. Mặc định ``0.0``.
    sigma : float, optional
        Độ lệch chuẩn :math:`\sigma > 0`. Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị PDF cùng kiểu vô hướng hoặc cùng shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``sigma <= 0`` hoặc đầu vào chứa ``NaN`` / ``inf``.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    mu_val = _validate_finite_float(mu, "mu")
    sigma_val = _validate_finite_float(sigma, "sigma")
    if sigma_val <= 0.0:
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma_val}.")

    inv_norm = 1.0 / (sigma_val * math.sqrt(2.0 * math.pi))
    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        z = (xv - mu_val) / sigma_val
        return float(inv_norm * math.exp(-0.5 * z * z))

    x_arr = _as_real_array_copy(x, "x")
    z = (x_arr - mu_val) / sigma_val
    return inv_norm * np.exp(-0.5 * z * z)


def normal_cdf(
    x: float | np.ndarray,
    mu: float = 0.0,
    sigma: float = 1.0,
) -> float | np.ndarray:
    """Tính hàm phân phối tích lũy (CDF) của phân phối Chuẩn N(mu, sigma^2).

    Công thức toán học
    ------------------
    .. math::
        F(x) = \frac{1}{2}\left[1 + \operatorname{erf}\left(
        \frac{x - \mu}{\sigma\sqrt{2}}\right)\right]

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính CDF.
    mu : float, optional
        Kỳ vọng :math:`\mu`. Mặc định ``0.0``.
    sigma : float, optional
        Độ lệch chuẩn :math:`\sigma > 0`. Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị CDF cùng kiểu vô hướng hoặc cùng shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``sigma <= 0`` hoặc đầu vào chứa ``NaN`` / ``inf``.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    mu_val = _validate_finite_float(mu, "mu")
    sigma_val = _validate_finite_float(sigma, "sigma")
    if sigma_val <= 0.0:
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma_val}.")

    denom = sigma_val * math.sqrt(2.0)
    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        return float(0.5 * (1.0 + math.erf((xv - mu_val) / denom)))

    x_arr = _as_real_array_copy(x, "x")
    out = np.empty_like(x_arr, dtype=np.float64)
    flat_x = x_arr.ravel()
    flat_out = out.ravel()
    for idx in range(flat_x.size):
        flat_out[idx] = 0.5 * (1.0 + math.erf((float(flat_x[idx]) - mu_val) / denom))
    return out


def uniform_pdf(
    x: float | np.ndarray,
    a: float = 0.0,
    b: float = 1.0,
) -> float | np.ndarray:
    """Tính hàm mật độ xác suất (PDF) của phân phối Đều liên tục U(a, b).

    Công thức toán học
    ------------------
    .. math::
        f(x) = \begin{cases}
            \frac{1}{b - a}, & a \le x \le b \\
            0, & \text{ngược lại}
        \end{cases}

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính.
    a : float, optional
        Cận dưới. Mặc định ``0.0``.
    b : float, optional
        Cận trên (``a < b``). Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị PDF cùng kiểu/shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``a >= b`` hoặc đầu vào không hữu hạn.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    a_val = _validate_finite_float(a, "a")
    b_val = _validate_finite_float(b, "b")
    if a_val >= b_val:
        raise ValueError(f"Cần a < b, nhận được a={a_val}, b={b_val}.")

    density = 1.0 / (b_val - a_val)
    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        return float(density if a_val <= xv <= b_val else 0.0)

    x_arr = _as_real_array_copy(x, "x")
    return np.where((x_arr >= a_val) & (x_arr <= b_val), density, 0.0)


def uniform_cdf(
    x: float | np.ndarray,
    a: float = 0.0,
    b: float = 1.0,
) -> float | np.ndarray:
    """Tính hàm phân phối tích lũy (CDF) của phân phối Đều liên tục U(a, b).

    Công thức toán học
    ------------------
    .. math::
        F(x) = \begin{cases}
            0, & x < a \\
            \frac{x - a}{b - a}, & a \le x \le b \\
            1, & x > b
        \end{cases}

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính.
    a : float, optional
        Cận dưới. Mặc định ``0.0``.
    b : float, optional
        Cận trên (``a < b``). Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị CDF cùng kiểu/shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``a >= b`` hoặc đầu vào không hữu hạn.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    a_val = _validate_finite_float(a, "a")
    b_val = _validate_finite_float(b, "b")
    if a_val >= b_val:
        raise ValueError(f"Cần a < b, nhận được a={a_val}, b={b_val}.")

    span = b_val - a_val
    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        if xv < a_val:
            return 0.0
        if xv > b_val:
            return 1.0
        return float((xv - a_val) / span)

    x_arr = _as_real_array_copy(x, "x")
    return np.clip((x_arr - a_val) / span, 0.0, 1.0)


def exponential_pdf(x: float | np.ndarray, lam: float = 1.0) -> float | np.ndarray:
    """Tính hàm mật độ xác suất (PDF) của phân phối Mũ Exp(lam).

    Công thức toán học
    ------------------
    .. math::
        f(x) = \begin{cases}
            \lambda e^{-\lambda x}, & x \ge 0 \\
            0, & x < 0
        \end{cases}

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính.
    lam : float, optional
        Tham số tốc độ :math:`\lambda > 0`. Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị PDF cùng kiểu/shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``lam <= 0`` hoặc đầu vào không hữu hạn.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam_val}.")

    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        return float(lam_val * math.exp(-lam_val * xv)) if xv >= 0.0 else 0.0

    x_arr = _as_real_array_copy(x, "x")
    safe_x = np.where(x_arr >= 0.0, x_arr, 0.0)
    return np.where(x_arr >= 0.0, lam_val * np.exp(-lam_val * safe_x), 0.0)


def exponential_cdf(x: float | np.ndarray, lam: float = 1.0) -> float | np.ndarray:
    """Tính hàm phân phối tích lũy (CDF) của phân phối Mũ Exp(lam).

    Công thức toán học
    ------------------
    .. math::
        F(x) = \begin{cases}
            1 - e^{-\lambda x}, & x \ge 0 \\
            0, & x < 0
        \end{cases}

    Parameters
    ----------
    x : float | np.ndarray
        Điểm (hoặc mảng điểm) cần tính.
    lam : float, optional
        Tham số tốc độ :math:`\lambda > 0`. Mặc định ``1.0``.

    Returns
    -------
    float | np.ndarray
        Giá trị CDF cùng kiểu/shape với ``x``.

    Raises
    ------
    ValueError
        Nếu ``lam <= 0`` hoặc đầu vào không hữu hạn.

    Complexity
    ----------
    Thời gian: :math:`O(|x|)`. Không gian: :math:`O(|x|)`.
    """
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam_val}.")

    if np.ndim(x) == 0:
        xv = _validate_finite_float(x, "x")
        return float(1.0 - math.exp(-lam_val * xv)) if xv >= 0.0 else 0.0

    x_arr = _as_real_array_copy(x, "x")
    safe_x = np.where(x_arr >= 0.0, x_arr, 0.0)
    return np.where(x_arr >= 0.0, 1.0 - np.exp(-lam_val * safe_x), 0.0)


def sample_uniform_inv(
    a: float,
    b: float,
    size: int,
    seed: int = 42,
) -> np.ndarray:
    """Sinh mẫu phân phối Đều U(a, b) bằng phương pháp biến đổi ngược.

    Công thức toán học
    ------------------
    .. math::
        X = a + (b - a) U, \quad U \sim U(0, 1)

    Parameters
    ----------
    a : float
        Cận dưới.
    b : float
        Cận trên (``a < b``).
    size : int
        Số lượng mẫu cần sinh (``size > 0``).
    seed : int, optional
        Hạt giống cố định cho ``np.random.default_rng(seed)``.

    Returns
    -------
    np.ndarray
        Mảng 1D kiểu ``np.float64`` shape ``(size,)``.

    Raises
    ------
    ValueError
        Nếu ``a >= b`` hoặc ``size <= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(\text{size})`. Không gian: :math:`O(\text{size})`.
    """
    a_val = _validate_finite_float(a, "a")
    b_val = _validate_finite_float(b, "b")
    if a_val >= b_val:
        raise ValueError(f"Cần a < b, nhận được a={a_val}, b={b_val}.")
    size_int = _validate_pos_int(size, "size")
    seed_int = _validate_nonneg_int(seed, "seed")

    rng = np.random.default_rng(seed_int)
    u = rng.random(size_int)
    return a_val + (b_val - a_val) * u


def sample_exponential_inv(
    lam: float,
    size: int,
    seed: int = 42,
) -> np.ndarray:
    """Sinh mẫu phân phối Mũ Exp(lam) bằng phương pháp biến đổi ngược.

    Công thức toán học
    ------------------
    .. math::
        X = -\frac{1}{\lambda} \ln(1 - U), \quad U \in [0, 1)

    Do :math:`U \in [0, 1)` nên :math:`1 - U \in (0, 1]`, đảm bảo không gặp :math:`\ln(0)`.

    Parameters
    ----------
    lam : float
        Tham số tốc độ :math:`\lambda > 0`.
    size : int
        Số lượng mẫu cần sinh (``size > 0``).
    seed : int, optional
        Hạt giống cố định cho ``np.random.default_rng(seed)``.

    Returns
    -------
    np.ndarray
        Mảng 1D kiểu ``np.float64`` shape ``(size,)``.

    Raises
    ------
    ValueError
        Nếu ``lam <= 0`` hoặc ``size <= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(\text{size})`. Không gian: :math:`O(\text{size})`.
    """
    lam_val = _validate_finite_float(lam, "lam")
    if lam_val <= 0.0:
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam_val}.")
    size_int = _validate_pos_int(size, "size")
    seed_int = _validate_nonneg_int(seed, "seed")

    rng = np.random.default_rng(seed_int)
    u = rng.random(size_int)
    return -np.log(1.0 - u) / lam_val


def markov_bound(mean: float, a: float) -> float:
    """Tính cận trên theo bất đẳng thức Markov cho biến ngẫu nhiên không âm.

    Công thức toán học
    ------------------
    .. math::
        P(X \ge a) \le \frac{E[X]}{a}, \quad X \ge 0,\; E[X] \ge 0,\; a > 0

    Parameters
    ----------
    mean : float
        Kỳ vọng :math:`E[X] \ge 0`.
    a : float
        Ngưỡng dương :math:`a > 0`.

    Returns
    -------
    float
        Giá trị cận trên :math:`E[X] / a`.

    Raises
    ------
    ValueError
        Nếu ``mean < 0`` hoặc ``a <= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(1)`. Không gian: :math:`O(1)`.
    """
    mean_val = _validate_finite_float(mean, "mean")
    a_val = _validate_finite_float(a, "a")
    if mean_val < 0.0:
        raise ValueError(
            f"Bất đẳng thức Markov yêu cầu E[X] >= 0, nhận được mean={mean_val}."
        )
    if a_val <= 0.0:
        raise ValueError(f"Ngưỡng a phải > 0, nhận được a={a_val}.")
    return float(mean_val / a_val)


def chebyshev_bound(var: float, eps: float) -> float:
    """Tính cận trên theo bất đẳng thức Chebyshev.

    Công thức toán học
    ------------------
    .. math::
        P(|X - \mu| \ge \varepsilon) \le \frac{D[X]}{\varepsilon^2},
        \quad D[X] \ge 0,\; \varepsilon > 0

    Parameters
    ----------
    var : float
        Phương sai :math:`D[X] \ge 0`.
    eps : float
        Độ lệch dương :math:`\varepsilon > 0`.

    Returns
    -------
    float
        Giá trị cận trên :math:`D[X] / \varepsilon^2`.

    Raises
    ------
    ValueError
        Nếu ``var < 0`` hoặc ``eps <= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(1)`. Không gian: :math:`O(1)`.
    """
    var_val = _validate_finite_float(var, "var")
    eps_val = _validate_finite_float(eps, "eps")
    if var_val < 0.0:
        raise ValueError(f"Phương sai var phải >= 0, nhận được var={var_val}.")
    if eps_val <= 0.0:
        raise ValueError(f"Độ lệch eps phải > 0, nhận được eps={eps_val}.")
    return float(var_val / (eps_val * eps_val))


def discrete_1d_stats(
    values: np.ndarray,
    probs: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> dict[str, float]:
    """Tính các đặc trưng số của đại lượng ngẫu nhiên rời rạc 1D (công thức 2 lượt).

    Công thức toán học
    ------------------
    .. math::
        E[X] = \sum_{i=1}^{m} x_i p_i, \qquad
        D[X] = \sum_{i=1}^{m} (x_i - E[X])^2 p_i, \qquad
        \sigma = \sqrt{D[X]}

    Sử dụng công thức phương sai hai lượt để tránh triệt tiêu chữ số có nghĩa
    khi dữ liệu có giá trị rất lớn (ví dụ :math:`10^9 + 1`).

    Parameters
    ----------
    values : np.ndarray
        Mảng 1D các giá trị :math:`x_i`, shape ``(m,)``.
    probs : np.ndarray
        Mảng 1D các xác suất tương ứng :math:`p_i`, shape ``(m,)``.
    tol : float, optional
        Dung sai kiểm tra tổng xác suất bằng 1 và tìm trung vị.

    Returns
    -------
    dict[str, float]
        Từ điển chứa các khóa: ``'mean'``, ``'var'``, ``'std'``, ``'mode'``, ``'median'``.

    Raises
    ------
    ValueError
        Nếu đầu vào không phải 1D, lệch kích thước, xác suất âm hoặc tổng khác 1 quá ``tol``.

    Complexity
    ----------
    Thời gian: :math:`O(m \log m)` do sắp xếp tìm trung vị. Không gian: :math:`O(m)`.
    """
    tol_val = _validate_finite_float(tol, "tol")
    if tol_val <= 0.0:
        raise ValueError("Dung sai tol phải > 0.")

    x = _as_real_array_copy(values, "values", expected_ndim=1)
    p = _validate_prob_vector(probs, "probs", tol=tol_val)

    if x.shape != p.shape:
        raise ValueError(
            f"values {x.shape} và probs {p.shape} phải cùng kích thước."
        )

    # Sắp xếp và gộp các giá trị trùng nhau (nếu có) trên bản sao
    order = np.argsort(x)
    x_sorted = x[order]
    p_sorted = p[order]

    uniq_x, inv_idx = np.unique(x_sorted, return_inverse=True)
    uniq_p = np.zeros(uniq_x.shape[0], dtype=np.float64)
    for idx in range(p_sorted.shape[0]):
        uniq_p[inv_idx[idx]] += p_sorted[idx]

    mean_val = float(np.sum(uniq_x * uniq_p))
    diff = uniq_x - mean_val
    var_val = float(np.sum((diff * diff) * uniq_p))
    if var_val < 0.0 and abs(var_val) <= tol_val:
        var_val = 0.0
    std_val = float(math.sqrt(max(0.0, var_val)))

    mode_idx = int(np.argmax(uniq_p))
    mode_val = float(uniq_x[mode_idx])

    cdf = np.cumsum(uniq_p)
    median_val = float(uniq_x[-1])
    for i in range(uniq_x.shape[0]):
        if abs(float(cdf[i]) - 0.5) <= tol_val and i + 1 < uniq_x.shape[0]:
            median_val = float(0.5 * (uniq_x[i] + uniq_x[i + 1]))
            break
        if float(cdf[i]) >= 0.5 - tol_val:
            median_val = float(uniq_x[i])
            break

    return {
        "mean": mean_val,
        "var": var_val,
        "std": std_val,
        "mode": mode_val,
        "median": median_val,
    }


def _validate_2d_joint(
    x: np.ndarray,
    y: np.ndarray,
    joint: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm tra bảng phân phối đồng thời 2D và trả về bản sao an toàn."""
    tol_val = _validate_finite_float(tol, "tol")
    if tol_val <= 0.0:
        raise ValueError("Dung sai tol phải > 0.")

    x_arr = _as_real_array_copy(x, "x", expected_ndim=1)
    y_arr = _as_real_array_copy(y, "y", expected_ndim=1)
    j_arr = _as_real_array_copy(joint, "joint", expected_ndim=2)

    if j_arr.shape != (x_arr.shape[0], y_arr.shape[0]):
        raise ValueError(
            f"joint phải có shape ({x_arr.shape[0]}, {y_arr.shape[0]}), "
            f"nhận được {j_arr.shape}."
        )
    if np.any(j_arr < -tol_val):
        raise ValueError("Bảng xác suất đồng thời joint không được chứa giá trị âm.")
    j_arr = np.where(j_arr < 0.0, 0.0, j_arr)

    total = float(np.sum(j_arr))
    if abs(total - 1.0) > tol_val:
        raise ValueError(
            f"Tổng xác suất đồng thời phải bằng 1 trong dung sai {tol_val}, "
            f"nhận được {total:.15f}."
        )
    return x_arr, y_arr, j_arr


def discrete_2d_analysis(
    x: np.ndarray,
    y: np.ndarray,
    joint: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> dict[str, Any]:
    """Phân tích vector ngẫu nhiên rời rạc 2D (X, Y): biên, Cov, tương quan, kỳ vọng điều kiện.

    Công thức toán học
    ------------------
    .. math::
        p_X(x_i) = \sum_j p_{ij}, \quad p_Y(y_j) = \sum_i p_{ij}
    .. math::
        \operatorname{Cov}(X, Y) = \sum_{i,j} (x_i - E[X])(y_j - E[Y]) p_{ij},
        \quad \rho(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\sqrt{D[X] D[Y]}}
    .. math::
        E[Y \mid X = x_i] = \sum_j y_j \frac{p_{ij}}{p_X(x_i)}

    Parameters
    ----------
    x : np.ndarray
        Các giá trị của X, shape ``(m,)``.
    y : np.ndarray
        Các giá trị của Y, shape ``(k,)``.
    joint : np.ndarray
        Bảng xác suất đồng thời :math:`P(X = x_i, Y = y_j)`, shape ``(m, k)``.
    tol : float, optional
        Dung sai kiểm tra tổng xác suất, phương sai bằng 0 và xác suất biên bằng 0.

    Returns
    -------
    dict[str, Any]
        Từ điển chứa ``p_x``, ``p_y``, ``mean_x``, ``mean_y``, ``var_x``, ``var_y``,
        ``std_x``, ``std_y``, ``cov``, ``corr``, ``cond_exp_y_given_x``, ``law_total_exp``.

    Raises
    ------
    ValueError
        Nếu đầu vào sai chiều/không hợp lệ, biến hằng (:math:`D[X] \le \text{tol}` hoặc
        :math:`D[Y] \le \text{tol}`), hoặc tồn tại xác suất biên :math:`p_X(x_i) \le \text{tol}`.

    Complexity
    ----------
    Thời gian: :math:`O(m \cdot k)`. Không gian: :math:`O(m \cdot k)`.
    """
    x_arr, y_arr, j_arr = _validate_2d_joint(x, y, joint, tol=tol)
    m, k = j_arr.shape

    p_x = np.sum(j_arr, axis=1)
    p_y = np.sum(j_arr, axis=0)

    stats_x = discrete_1d_stats(x_arr, p_x, tol=tol)
    stats_y = discrete_1d_stats(y_arr, p_y, tol=tol)

    mean_x = stats_x["mean"]
    mean_y = stats_y["mean"]
    var_x = stats_x["var"]
    var_y = stats_y["var"]
    std_x = stats_x["std"]
    std_y = stats_y["std"]

    dx = x_arr - mean_x
    dy = y_arr - mean_y
    cov_val = 0.0
    for i in range(m):
        for j in range(k):
            cov_val += float(dx[i] * dy[j] * j_arr[i, j])

    if var_x <= tol or var_y <= tol:
        raise ValueError(
            "Không thể tính hệ số tương quan vì tồn tại biến hằng (phương sai <= tol)."
        )
    corr_val = float(cov_val / (std_x * std_y))

    cond_exp = np.zeros(m, dtype=np.float64)
    for i in range(m):
        if float(p_x[i]) <= tol:
            raise ValueError(
                f"Xác suất biên p_X[{i}] = {p_x[i]:.3e} <= tol ({tol:.1e}), "
                "không xác định kỳ vọng có điều kiện E[Y | X = x_i]."
            )
        cond_exp[i] = float(np.sum(y_arr * j_arr[i, :])) / float(p_x[i])

    law_total_exp = float(np.sum(p_x * cond_exp))

    return {
        "p_x": p_x,
        "p_y": p_y,
        "mean_x": mean_x,
        "mean_y": mean_y,
        "var_x": var_x,
        "var_y": var_y,
        "std_x": std_x,
        "std_y": std_y,
        "cov": float(cov_val),
        "corr": corr_val,
        "cond_exp_y_given_x": cond_exp,
        "law_total_exp": law_total_exp,
    }


def min_variance_portfolio(
    x: np.ndarray,
    y: np.ndarray,
    joint: np.ndarray,
    tol: float = DEFAULT_TOL,
) -> tuple[float, float, float]:
    """Tìm tỷ trọng tối ưu s* tối thiểu hóa phương sai danh mục W(s) = sX + (1 - s)Y.

    Công thức toán học
    ------------------
    .. math::
        s^* = \operatorname{clip}\left(
            \frac{D[Y] - \operatorname{Cov}(X, Y)}{D[X] + D[Y] - 2\operatorname{Cov}(X, Y)},
            0, 1
        \right)
    .. math::
        \operatorname{Var}(W(s^*)) = (s^*)^2 D[X] + (1 - s^*)^2 D[Y]
        + 2 s^* (1 - s^*) \operatorname{Cov}(X, Y)

    Parameters
    ----------
    x : np.ndarray
        Các giá trị lợi suất tài sản X, shape ``(m,)``.
    y : np.ndarray
        Các giá trị lợi suất tài sản Y, shape ``(k,)``.
    joint : np.ndarray
        Bảng xác suất đồng thời, shape ``(m, k)``.
    tol : float, optional
        Dung sai số học.

    Returns
    -------
    tuple[float, float, float]
        Bộ 3 giá trị ``(s_star, min_var, expected_return)`` gồm tỷ trọng tối ưu
        của tài sản X, phương sai tối thiểu và lợi suất kỳ vọng tại ``s_star``.

    Raises
    ------
    ValueError
        Nếu bảng xác suất đồng thời không hợp lệ.

    Complexity
    ----------
    Thời gian: :math:`O(m \cdot k)`. Không gian: :math:`O(m \cdot k)`.
    """
    x_arr, y_arr, j_arr = _validate_2d_joint(x, y, joint, tol=tol)
    m, k = j_arr.shape

    p_x = np.sum(j_arr, axis=1)
    p_y = np.sum(j_arr, axis=0)
    stats_x = discrete_1d_stats(x_arr, p_x, tol=tol)
    stats_y = discrete_1d_stats(y_arr, p_y, tol=tol)

    mean_x, var_x = stats_x["mean"], stats_x["var"]
    mean_y, var_y = stats_y["mean"], stats_y["var"]

    dx = x_arr - mean_x
    dy = y_arr - mean_y
    cov_val = 0.0
    for i in range(m):
        for j in range(k):
            cov_val += float(dx[i] * dy[j] * j_arr[i, j])

    denom = var_x + var_y - 2.0 * cov_val
    if denom <= tol:
        s_star = 1.0 if var_x <= var_y else 0.0
    else:
        s_raw = (var_y - cov_val) / denom
        s_star = float(min(1.0, max(0.0, s_raw)))

    min_var = (
        (s_star * s_star) * var_x
        + ((1.0 - s_star) ** 2) * var_y
        + 2.0 * s_star * (1.0 - s_star) * cov_val
    )
    if min_var < 0.0 and abs(min_var) <= tol:
        min_var = 0.0
    expected_return = s_star * mean_x + (1.0 - s_star) * mean_y

    return float(s_star), float(min_var), float(expected_return)


# ============================================================================
# BÀI 3: CHUẨN NHIỀU CHIỀU (CHOLESKY + BOX-MULLER) & CATEGORICAL NAIVE BAYES
# ============================================================================


def cholesky(A: np.ndarray, tol: float = DEFAULT_TOL) -> np.ndarray:
    """Phân rã Cholesky A = L * L^T cho ma trận đối xứng xác định dương (tự cài).

    Công thức toán học
    ------------------
    Với :math:`A \in \mathbb{R}^{d \times d}` đối xứng xác định dương, tìm ma trận
    tam giác dưới :math:`L` sao cho :math:`A = L L^T`:

    .. math::
        L_{ii} = \sqrt{A_{ii} - \sum_{k=0}^{i-1} L_{ik}^2}, \qquad
        L_{ji} = \frac{1}{L_{ii}}\left(A_{ji} - \sum_{k=0}^{i-1} L_{jk} L_{ik}\right)
        \quad (j > i)

    Parameters
    ----------
    A : np.ndarray
        Ma trận vuông đối xứng xác định dương, shape ``(d, d)``.
    tol : float, optional
        Dung sai kiểm tra đối xứng và xác định dương.

    Returns
    -------
    np.ndarray
        Ma trận tam giác dưới ``L`` kiểu ``np.float64``, shape ``(d, d)``.

    Raises
    ------
    ValueError
        Nếu ``A`` không vuông 2D, không đối xứng hoặc không xác định dương.

    Complexity
    ----------
    Thời gian: :math:`O(d^3 / 3)`. Không gian: :math:`O(d^2)`.
    """
    tol_val = _validate_finite_float(tol, "tol")
    if tol_val <= 0.0:
        raise ValueError("Dung sai tol phải > 0.")

    M = _as_real_array_copy(A, "A", expected_ndim=2)
    d, cols = M.shape
    if d != cols:
        raise ValueError(f"Ma trận A phải là ma trận vuông, nhận được shape {M.shape}.")

    # Kiểm tra đối xứng: |A_ij - A_ji| <= tol
    if not np.allclose(M, M.T, rtol=0.0, atol=tol_val):
        raise ValueError("Ma trận A không đối xứng (vi phạm |A - A^T| <= tol).")

    L = np.zeros((d, d), dtype=np.float64)
    for i in range(d):
        for j in range(i + 1):
            acc = 0.0
            for k in range(j):
                acc += L[i, k] * L[j, k]
            if i == j:
                diag_val = M[i, i] - acc
                if diag_val <= tol_val:
                    raise ValueError(
                        f"Ma trận A không xác định dương tại trục ({i}, {i}): "
                        f"giá trị dưới căn = {diag_val:.3e} <= tol."
                    )
                L[i, j] = math.sqrt(diag_val)
            else:
                L[i, j] = (M[i, j] - acc) / L[j, j]
    return L


def sample_mvn(
    mu: np.ndarray,
    cov: np.ndarray,
    n_samples: int,
    seed: int = 42,
    tol: float = DEFAULT_TOL,
) -> np.ndarray:
    """Sinh mẫu từ phân phối Chuẩn nhiều chiều N(mu, cov) bằng Box-Muller và Cholesky.

    Công thức toán học
    ------------------
    1. Sinh :math:`Z \sim \mathcal{N}(0, I_d)` từ cặp :math:`U_1, U_2 \sim U(0, 1)`
       bằng biến đổi Box-Muller:

       .. math::
           Z_0 = \sqrt{-2 \ln U_1}\cos(2\pi U_2), \qquad
           Z_1 = \sqrt{-2 \ln U_1}\sin(2\pi U_2)

    2. Phân rã Cholesky :math:`\Lambda = L L^T` và biến đổi affine:

       .. math::
           X = \mu + L Z

    Parameters
    ----------
    mu : np.ndarray
        Vector kỳ vọng, shape ``(d,)``.
    cov : np.ndarray
        Ma trận hiệp phương sai đối xứng xác định dương, shape ``(d, d)``.
    n_samples : int
        Số lượng mẫu cần sinh (``n_samples > 0``).
    seed : int, optional
        Hạt giống cố định cho ``np.random.default_rng(seed)``.
    tol : float, optional
        Dung sai kiểm tra đối xứng và xác định dương của ``cov``.

    Returns
    -------
    np.ndarray
        Ma trận mẫu kiểu ``np.float64`` có shape ``(n_samples, d)``.

    Raises
    ------
    ValueError
        Nếu ``mu`` hoặc ``cov`` sai kích thước, ``cov`` không đối xứng/không xác định dương,
        hoặc ``n_samples <= 0``.

    Complexity
    ----------
    Thời gian: :math:`O(d^3 + N \cdot d^2)`. Không gian: :math:`O(N \cdot d + d^2)`.
    """
    mu_arr = _as_real_array_copy(mu, "mu", expected_ndim=1)
    cov_arr = _as_real_array_copy(cov, "cov", expected_ndim=2)
    n_int = _validate_pos_int(n_samples, "n_samples")
    seed_int = _validate_nonneg_int(seed, "seed")

    d = mu_arr.shape[0]
    if cov_arr.shape != (d, d):
        raise ValueError(
            f"cov phải có shape ({d}, {d}) khớp với mu shape ({d},), "
            f"nhận được {cov_arr.shape}."
        )

    L = cholesky(cov_arr, tol=tol)

    total = n_int * d
    n_pairs = (total + 1) // 2
    rng = np.random.default_rng(seed_int)
    # 1.0 - rng.random(...) nằm trong (0, 1] nên tránh ln(0)
    u1 = 1.0 - rng.random(n_pairs)
    u2 = rng.random(n_pairs)

    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * math.pi * u2
    z0 = radius * np.cos(angle)
    z1 = radius * np.sin(angle)

    z_all = np.concatenate((z0, z1))[:total].reshape((n_int, d))

    # Tính X = mu + Z * L^T bằng phép toán phần tử (không dùng toán tử nhân ma trận cấm)
    X = np.empty((n_int, d), dtype=np.float64)
    for i in range(d):
        col = np.full(n_int, mu_arr[i], dtype=np.float64)
        for j in range(i + 1):
            col += L[i, j] * z_all[:, j]
        X[:, i] = col

    return X


def estimate_mvn_params(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ước lượng vector kỳ vọng mẫu và ma trận hiệp phương sai mẫu hiệu chỉnh.

    Công thức toán học
    ------------------
    Với tập mẫu :math:`X \in \mathbb{R}^{N \times d}` (:math:`N \ge 2`):

    .. math::
        \hat{\mu} = \frac{1}{N} \sum_{i=1}^{N} x_i, \qquad
        \hat{\Lambda} = \frac{1}{N - 1} \sum_{i=1}^{N} (x_i - \hat{\mu})(x_i - \hat{\mu})^T

    Parameters
    ----------
    X : np.ndarray
        Ma trận dữ liệu 2D, shape ``(N, d)`` với ``N >= 2``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Gồm ``(mu_hat, cov_hat)`` có shape lần lượt là ``(d,)`` và ``(d, d)``.

    Raises
    ------
    ValueError
        Nếu ``X`` không phải mảng 2D, chứa ``NaN``/``inf`` hoặc ``N <= 1``.

    Complexity
    ----------
    Thời gian: :math:`O(N \cdot d^2)`. Không gian: :math:`O(N \cdot d + d^2)`.
    """
    X_arr = _as_real_array_copy(X, "X", expected_ndim=2)
    n_samples, d = X_arr.shape
    if n_samples <= 1:
        raise ValueError(
            f"Cần tối thiểu N >= 2 mẫu để ước lượng hiệp phương sai hiệu chỉnh, "
            f"nhận được N={n_samples}."
        )

    mu_hat = np.sum(X_arr, axis=0) / float(n_samples)
    centered = X_arr - mu_hat

    cov_hat = np.zeros((d, d), dtype=np.float64)
    denom = float(n_samples - 1)
    for i in range(d):
        for j in range(i, d):
            val = float(np.sum(centered[:, i] * centered[:, j])) / denom
            cov_hat[i, j] = val
            cov_hat[j, i] = val

    return mu_hat, cov_hat


class CategoricalNaiveBayes:
    """Bộ phân loại Categorical Naive Bayes có làm trơn Laplace và ổn định log-sum-exp.

    Công thức toán học
    ------------------
    Với tham số làm trơn :math:`\alpha \ge 0`, số giá trị rời rạc :math:`K_j` của
    đặc trưng thứ :math:`j`, số mẫu lớp :math:`c` là :math:`N_c`:

    .. math::
        P(y = c) = \frac{N_c}{N}, \qquad
        P(x_j = v \mid y = c) = \frac{N_{c, j, v} + \alpha}{N_c + \alpha K_j}

    Log xác suất hậu nghiệm được chuẩn hóa ổn định bằng kỹ thuật ``log-sum-exp``:

    .. math::
        \log P(y = c \mid x) = \ell_c(x) - \log \sum_{c'} \exp(\ell_{c'}(x))

    Parameters
    ----------
    alpha : float, optional
        Tham số làm trơn Laplace (``alpha >= 0``). Mặc định ``1.0``.

    Raises
    ------
    ValueError
        Nếu ``alpha < 0`` hoặc không hữu hạn.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        alpha_val = _validate_finite_float(alpha, "alpha")
        if alpha_val < 0.0:
            raise ValueError(f"Tham số làm trơn alpha phải >= 0, nhận được {alpha_val}.")
        self.alpha: float = alpha_val
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: list[np.ndarray] | None = None
        self.n_categories_: list[int] | None = None
        self.n_features_: int = 0
        self._is_fitted: bool = False

    @staticmethod
    def _validate_categorical_X(X: np.ndarray, name: str = "X") -> np.ndarray:
        """Kiểm tra ma trận đặc trưng rời rạc 2D gồm các số nguyên không âm."""
        raw = np.asarray(X)
        if np.iscomplexobj(raw) or raw.dtype == bool:
            raise ValueError(f"Ma trận {name} phải chứa các số nguyên không âm.")
        arr = np.array(raw, dtype=np.float64, copy=True)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError(f"Ma trận {name} phải là mảng 2D không rỗng.")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Ma trận {name} chứa giá trị NaN hoặc inf.")
        if np.any(arr < 0.0) or not np.all(arr == np.floor(arr)):
            raise ValueError(f"Mọi phần tử của {name} phải là số nguyên không âm.")
        return arr.astype(np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> CategoricalNaiveBayes:
        """Huấn luyện mô hình trên tập dữ liệu rời rạc (X, y).

        Parameters
        ----------
        X : np.ndarray
            Ma trận đặc trưng rời rạc nguyên không âm, shape ``(N, d)``.
        y : np.ndarray
            Vector nhãn lớp, shape ``(N,)``.

        Returns
        -------
        CategoricalNaiveBayes
            Chính đối tượng mô hình sau khi đã huấn luyện.

        Raises
        ------
        ValueError
            Nếu ``X`` không phải 2D nguyên không âm, ``y`` không phải 1D hoặc lệch số mẫu.

        Complexity
        ----------
        Thời gian: :math:`O(N \cdot d + C \cdot \sum_j K_j)`.
        """
        X_int = self._validate_categorical_X(X, "X")
        y_raw = np.asarray(y)
        if y_raw.ndim != 1 or y_raw.size == 0:
            raise ValueError("Vector nhãn y phải là mảng 1D không rỗng.")
        y_copy = np.array(y_raw, copy=True)
        if X_int.shape[0] != y_copy.shape[0]:
            raise ValueError(
                f"Số mẫu của X ({X_int.shape[0]}) không khớp với y ({y_copy.shape[0]})."
            )

        n_samples, n_features = X_int.shape
        classes = np.unique(y_copy)
        n_classes = classes.shape[0]

        class_log_prior = np.zeros(n_classes, dtype=np.float64)
        n_categories = [int(np.max(X_int[:, j])) + 1 for j in range(n_features)]
        feature_log_prob: list[np.ndarray] = [
            np.zeros((n_classes, n_categories[j]), dtype=np.float64)
            for j in range(n_features)
        ]

        for c_idx, cls in enumerate(classes):
            mask = y_copy == cls
            n_c = int(np.sum(mask))
            class_log_prior[c_idx] = math.log(float(n_c) / float(n_samples))
            X_c = X_int[mask]

            for j in range(n_features):
                k_j = n_categories[j]
                denom = float(n_c) + self.alpha * float(k_j)
                col_c = X_c[:, j]
                for v in range(k_j):
                    count = float(np.sum(col_c == v))
                    numer = count + self.alpha
                    if numer == 0.0:
                        feature_log_prob[j][c_idx, v] = -math.inf
                    else:
                        feature_log_prob[j][c_idx, v] = math.log(numer / denom)

        self.classes_ = classes
        self.class_log_prior_ = class_log_prior
        self.feature_log_prob_ = feature_log_prob
        self.n_categories_ = n_categories
        self.n_features_ = n_features
        self._is_fitted = True
        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính log xác suất hậu nghiệm cho từng mẫu trong X bằng log-sum-exp.

        Parameters
        ----------
        X : np.ndarray
            Ma trận đặc trưng kiểm thử, shape ``(M, d)``.

        Returns
        -------
        np.ndarray
            Ma trận log xác suất hậu nghiệm, shape ``(M, C)``.

        Raises
        ------
        ValueError
            Nếu gọi trước ``fit``, sai số đặc trưng ``d`` hoặc chứa giá trị ngoài phạm vi học.
        """
        if (
            not self._is_fitted
            or self.classes_ is None
            or self.class_log_prior_ is None
            or self.feature_log_prob_ is None
            or self.n_categories_ is None
        ):
            raise ValueError("Mô hình chưa được huấn luyện; hãy gọi fit(X, y) trước.")

        X_int = self._validate_categorical_X(X, "X")
        if X_int.shape[1] != self.n_features_:
            raise ValueError(
                f"X phải có đúng {self.n_features_} đặc trưng, "
                f"nhận được {X_int.shape[1]}."
            )

        m_samples = X_int.shape[0]
        n_classes = self.classes_.shape[0]
        jll = np.zeros((m_samples, n_classes), dtype=np.float64)

        for m_idx in range(m_samples):
            for c_idx in range(n_classes):
                score = float(self.class_log_prior_[c_idx])
                for j in range(self.n_features_):
                    val = int(X_int[m_idx, j])
                    if val >= self.n_categories_[j]:
                        raise ValueError(
                            f"Đặc trưng thứ {j} có giá trị {val} vượt quá số danh mục "
                            f"đã học ({self.n_categories_[j]})."
                        )
                    score += float(self.feature_log_prob_[j][c_idx, val])
                jll[m_idx, c_idx] = score

        # Chuẩn hóa ổn định số học bằng log-sum-exp theo từng hàng
        max_jll = np.max(jll, axis=1, keepdims=True)
        shifted = jll - max_jll
        log_norm = max_jll + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return jll - log_norm

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính xác suất hậu nghiệm P(y = c | x) cho từng mẫu trong X.

        Parameters
        ----------
        X : np.ndarray
            Ma trận đặc trưng kiểm thử, shape ``(M, d)``.

        Returns
        -------
        np.ndarray
            Ma trận xác suất hậu nghiệm kiểu ``np.float64``, shape ``(M, C)``.
        """
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp có xác suất hậu nghiệm lớn nhất cho từng mẫu trong X.

        Parameters
        ----------
        X : np.ndarray
            Ma trận đặc trưng kiểm thử, shape ``(M, d)``.

        Returns
        -------
        np.ndarray
            Vector nhãn dự đoán, shape ``(M,)``.
        """
        proba = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(proba, axis=1)]
