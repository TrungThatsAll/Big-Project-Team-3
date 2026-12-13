"""
Chương 6 – Bài 6.2: Bộ phân loại sinh Gaussian (MLE) & Hồi quy Ridge (MAP)

PHẦN A – Gaussian Generative Classifier (LDA):
    - Ước lượng MLE: π̂ₖ, μ̂ₖ, Σ̂
    - Phân loại bằng quy tắc Bayes (Log-Sum-Exp để ổn định số học)

    Công thức:
        π̂ₖ = Nₖ / N
        μ̂ₖ = (1/Nₖ) Σ_{i:yᵢ=k} xᵢ
        Σ̂  = (1/N) Σₖ Σ_{i:yᵢ=k} (xᵢ - μ̂ₖ)(xᵢ - μ̂ₖ)ᵀ      [shared covariance, MLE]
        P(Cₖ|x) ∝ π̂ₖ · N(x | μ̂ₖ, Σ̂)

PHẦN B – Ridge Regression (MAP Gaussian prior):
    - Prior: w ~ N(0, τ²I),  noise: ε ~ N(0, σ²)
    - Hệ số chính quy hóa: λ = σ² / τ²
    - Nghiệm dạng đóng: ŵ_MAP = (XᵀX + λI)⁻¹ Xᵀy

Tuân thủ RULES.md:
  - Không dùng sklearn trong src/
  - Nghịch đảo ma trận bằng Gauss-Jordan (tái dùng từ ch2_polynomial_derivative)
  - Luôn kiểm tra ndim, shape; không mutate đầu vào
"""

import sys
from pathlib import Path

import numpy as np

# Tái sử dụng Gauss-Jordan từ Chương 2
_CH2_SRC = Path(__file__).resolve().parents[2] / "ch2_vector_spaces" / "src"
if str(_CH2_SRC) not in sys.path:
    sys.path.insert(0, str(_CH2_SRC))

from ch2_polynomial_derivative import rref_and_pivots  # noqa: E402


def _as_2d_finite(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Kiểm tra mảng thực 2D hữu hạn và trả bản sao float64; O(N*d)."""
    raw = np.asarray(X)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2D, nhận ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


def _as_1d_finite(y: np.ndarray, name: str = "y", n: int | None = None) -> np.ndarray:
    """Kiểm tra mảng thực 1D hữu hạn và trả bản sao float64; O(n)."""
    raw = np.asarray(y)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải là số thực, không hỗ trợ số phức.")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là mảng số thực.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} phải có {n} phần tử, nhận {arr.shape[0]}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return arr


def _as_1d_labels(y: np.ndarray, name: str = "y", n: int | None = None) -> np.ndarray:
    """Kiểm tra nhãn 1D (giữ nguyên kiểu) và trả bản sao; O(n)."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} phải là mảng 1D, nhận ndim={arr.ndim}.")
    if arr.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if n is not None and arr.shape[0] != n:
        raise ValueError(f"{name} phải có {n} phần tử, nhận {arr.shape[0]}.")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return np.array(arr, copy=True)


# ===========================================================================
# PHẦN A: Gaussian Generative Classifier (MLE)
# ===========================================================================

class GaussianGenerativeClassifier:
    """Bộ phân loại sinh Gaussian (LDA) với ước lượng tham số MLE.

    Dùng Log-Sum-Exp để tính xác suất hậu nghiệm ổn định số học.

    Attributes:
        classes_     : Mảng các nhãn lớp duy nhất.
        priors_      : Dict {lớp k: π̂ₖ}.
        means_       : Dict {lớp k: μ̂ₖ}.
        cov_         : Ma trận hiệp phương sai dùng chung Σ̂, shape (d, d).
        cov_inv_     : Pseudo-inverse của Σ̂.
    """

    def __init__(self) -> None:
        self.classes_: np.ndarray | None = None
        # Khóa là nhãn gốc (int, float, str) chứ không ép về int.
        self.priors_: dict[object, float] = {}
        self.means_: dict[object, np.ndarray] = {}
        self.cov_: np.ndarray | None = None
        self.cov_inv_: np.ndarray | None = None

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianGenerativeClassifier":
        """Ước lượng MLE cho π̂ₖ, μ̂ₖ và Σ̂ dùng chung.

        Args:
            X (np.ndarray): Dữ liệu, shape (N, d).
            y (np.ndarray): Nhãn lớp nguyên, shape (N,).

        Returns:
            GaussianGenerativeClassifier: self.

        Raises:
            ValueError: Nếu kích thước không khớp hoặc lớp rỗng.
        """
        X_data = _as_2d_finite(X)
        y_data = _as_1d_labels(y, n=X_data.shape[0])
        N, d = X_data.shape

        self.classes_ = np.unique(y_data)
        self.priors_ = {}
        self.means_ = {}
        self.cov_ = np.zeros((d, d), dtype=np.float64)

        for c in self.classes_:
            X_c = X_data[y_data == c]
            N_c = X_c.shape[0]
            if N_c == 0:
                raise ValueError(f"Lớp {c} không có mẫu nào.")

            # MLE tiên nghiệm và kỳ vọng
            self.priors_[c] = N_c / N
            mu_c = np.sum(X_c, axis=0) / N_c   # (1/Nₖ) Σ xᵢ
            self.means_[c] = mu_c

            # Cộng dồn hiệp phương sai (MLE chia N, không phải N-1)
            diff = X_c - mu_c                   # (Nₖ, d)
            self.cov_ += diff.T @ diff          # (d, d)

        self.cov_ /= N
        # Pseudo-inverse để xử lý trường hợp Σ̂ gần suy biến
        self.cov_inv_ = np.linalg.pinv(self.cov_)
        return self

    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính xác suất hậu nghiệm P(Cₖ|x) theo quy tắc Bayes.

        Dùng kỹ thuật Log-Sum-Exp để tránh tràn số khi tính exp.
        log P(Cₖ|x) ∝ log π̂ₖ - ½ (x-μ̂ₖ)ᵀ Σ̂⁻¹ (x-μ̂ₖ)

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            np.ndarray: Ma trận xác suất, shape (N, K). Mỗi hàng tổng = 1.

        Raises:
            RuntimeError: Nếu chưa gọi fit().
        """
        if self.classes_ is None or self.cov_inv_ is None or self.cov_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")

        X_data = _as_2d_finite(X)
        if X_data.shape[1] != self.cov_.shape[0]:
            raise ValueError(
                f"X có {X_data.shape[1]} chiều, cần {self.cov_.shape[0]} chiều."
            )
        N, K = X_data.shape[0], len(self.classes_)
        log_scores = np.zeros((N, K), dtype=np.float64)

        for idx, c in enumerate(self.classes_):
            mu_c = self.means_[c]
            diff = X_data - mu_c                              # (N, d)
            # Khoảng cách Mahalanobis bình phương: (x-μ)ᵀ Σ⁻¹ (x-μ)
            mahal = np.sum((diff @ self.cov_inv_) * diff, axis=1)   # (N,)
            log_scores[:, idx] = np.log(self.priors_[c]) - 0.5 * mahal

        # Log-Sum-Exp để ổn định số học
        log_max = np.max(log_scores, axis=1, keepdims=True)
        exp_scores = np.exp(log_scores - log_max)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        return probs

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn lớp có xác suất hậu nghiệm cao nhất.

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            np.ndarray: Nhãn dự đoán, shape (N,).
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ===========================================================================
# PHẦN B: MAP Ridge Regression
# ===========================================================================

class MAPRidgeRegression:
    """Hồi quy Ridge dưới góc nhìn ước lượng MAP với Gaussian prior.

    Prior: w ~ N(0, τ²I)
    Noise: ε ~ N(0, σ²)
    λ = σ²/τ²

    Nghiệm dạng đóng:
        ŵ_MAP = (XᵀX + λI)⁻¹ Xᵀy

    Giải hệ Aw = b bằng Gauss-Jordan (tái dùng logic từ Chương 1/2).

    Attributes:
        alpha (float): Hệ số chính quy hóa λ.
        coef_ (np.ndarray | None): Vector trọng số ŵ, shape (d,).
    """

    def __init__(self, alpha: float = 1.0) -> None:
        try:
            alpha_f = float(alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"alpha phải là số thực, nhận {alpha!r}.") from exc
        if not np.isfinite(alpha_f) or alpha_f < 0:
            raise ValueError(f"alpha phải hữu hạn và >= 0, nhận {alpha_f}.")
        self.alpha = alpha_f
        self.coef_: np.ndarray | None = None

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MAPRidgeRegression":
        """Giải ŵ_MAP = (XᵀX + αI)⁻¹ Xᵀy bằng khử Gauss-Jordan.

        Args:
            X (np.ndarray): Shape (N, d).
            y (np.ndarray): Shape (N,).

        Returns:
            MAPRidgeRegression: self.

        Raises:
            ValueError: Nếu kích thước không hợp lệ.
        """
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError(f"alpha phải hữu hạn và >= 0, nhận {self.alpha}.")
        X_data = _as_2d_finite(X)
        y_data = _as_1d_finite(y, n=X_data.shape[0])
        d = X_data.shape[1]
        self.coef_ = None

        # A = XᵀX + λI  (xác định dương khi α > 0 → luôn khả nghịch)
        A = X_data.T @ X_data + self.alpha * np.eye(d, dtype=np.float64)
        b = X_data.T @ y_data   # shape (d,)

        # Giải hệ Aw = b bằng RREF trên ma trận bổ sung [A | b]
        aug = np.column_stack([A, b.reshape(-1, 1)])   # (d, d+1)
        rref_aug, pivots = rref_and_pivots(aug)

        if pivots != list(range(d)):
            raise ValueError(
                "Ma trận A suy biến hoặc hệ vô nghiệm, không tìm được nghiệm duy nhất."
            )

        self.coef_ = rref_aug[:, -1].copy()   # cột cuối sau RREF
        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán ŷ = X ŵ.

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            np.ndarray: Shape (N,).

        Raises:
            RuntimeError: Nếu chưa gọi fit().
        """
        if self.coef_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        X_data = _as_2d_finite(X)
        if X_data.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"X có {X_data.shape[1]} chiều, cần {self.coef_.shape[0]} chiều."
            )
        return X_data @ self.coef_


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # ---- Phần A: Gaussian Generative Classifier ----
    X0 = rng.normal(loc=[-2.0, -2.0], scale=1.0, size=(100, 2))
    X1 = rng.normal(loc=[ 2.0,  2.0], scale=1.0, size=(100, 2))
    X_clf = np.vstack([X0, X1])
    y_clf = np.array([0] * 100 + [1] * 100)

    clf = GaussianGenerativeClassifier().fit(X_clf, y_clf)
    probs = clf.predict_proba(X_clf)
    preds = clf.predict(X_clf)
    acc = float(np.mean(preds == y_clf))

    print("=" * 60)
    print("Chương 6 – Bài 6.2A: Gaussian Generative Classifier (MLE)")
    print("=" * 60)
    print(f"π̂₀ = {clf.priors_[0]:.4f},  π̂₁ = {clf.priors_[1]:.4f}")
    print(f"μ̂₀ = {clf.means_[0]}")
    print(f"μ̂₁ = {clf.means_[1]}")
    print(f"Độ chính xác: {acc:.4f}")
    print(f"Kiểm tra Σ hàng xác suất = 1: {np.allclose(probs.sum(axis=1), 1.0)}")

    # ---- Phần B: MAP Ridge Regression ----
    X_reg = rng.normal(size=(80, 4))
    true_w = np.array([1.5, -2.0, 0.5, 3.0])
    y_reg = X_reg @ true_w + rng.normal(0, 0.2, size=80)

    lam = 2.5
    model = MAPRidgeRegression(alpha=lam).fit(X_reg, y_reg)
    y_pred = model.predict(X_reg)
    mse = float(np.mean((y_reg - y_pred) ** 2))

    print("\n" + "=" * 60)
    print("Chương 6 – Bài 6.2B: MAP Ridge Regression")
    print("=" * 60)
    print(f"ŵ_MAP = {model.coef_}")
    print(f"True w = {true_w}")
    print(f"MSE trên tập huấn luyện: {mse:.6f}")
