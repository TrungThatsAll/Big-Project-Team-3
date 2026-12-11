"""
Chương 2 – Bài 2.2: Cài đặt PCA (Principal Component Analysis) từ đầu

Công thức:
    1. Mean centering: X̃ = X - μ,  μ = (1/N) Σ xᵢ
    2. Ma trận hiệp phương sai mẫu: Σ = X̃ᵀ X̃ / (N-1)
    3. Chéo hóa: Σ = V Λ Vᵀ  (dùng np.linalg.eigh cho ma trận đối xứng thực)
    4. Chiếu: Z = X̃ Wₖ,  Wₖ ∈ R^{d×k} gồm k vector riêng lớn nhất
    5. Tái tạo: X̂ = Z Wₖᵀ + μ
    6. MSE = (1 / N·d) ‖X - X̂‖_F²

Tuân thủ RULES.md:
  - Không dùng np.cov, sklearn.decomposition.PCA trong src/
  - Được phép dùng np.linalg.eigh (chéo hóa ma trận đối xứng thực)
  - Luôn kiểm tra ndim, shape; không mutate đầu vào
"""

import numpy as np


class CustomPCA:
    """Cài đặt thuật toán PCA từ đầu chỉ dùng NumPy cơ bản.

    Attributes:
        n_components (int): Số thành phần chính k.
        mean_ (np.ndarray | None): Vector trung bình mẫu, shape (d,).
        components_ (np.ndarray | None): Ma trận Wₖ, shape (d, k).
        explained_variance_ (np.ndarray | None): k trị riêng lớn nhất.
        explained_variance_ratio_ (np.ndarray | None): Tỷ lệ phương sai giải thích.
    """

    def __init__(self, n_components: int) -> None:
        if n_components < 1:
            raise ValueError("n_components phải >= 1.")
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "CustomPCA":
        """Học k thành phần chính từ dữ liệu huấn luyện.

        Quy trình:
            (1) μ = (1/N) Σ xᵢ
            (2) X̃ = X - μ
            (3) Σ = X̃ᵀ X̃ / (N-1)      [hiệp phương sai mẫu, ddof=1]
            (4) Σ vᵢ = λᵢ vᵢ            [dùng eigh, sắp giảm dần]
            (5) Wₖ = [v₁ | … | vₖ]

        Args:
            X (np.ndarray): Dữ liệu đầu vào, shape (N, d).

        Returns:
            CustomPCA: self (để hỗ trợ method chaining).

        Raises:
            ValueError: Nếu X không 2D, n_components > d, hoặc N < 2.
        """
        if X.ndim != 2:
            raise ValueError(f"X phải là mảng 2 chiều (N, d), nhận ndim={X.ndim}.")
        N, d = X.shape
        if self.n_components > d:
            raise ValueError(f"n_components={self.n_components} > số chiều d={d}.")
        if N < 2:
            raise ValueError("Cần ít nhất 2 mẫu để tính hiệp phương sai.")

        X_data = X.astype(np.float64).copy()

        # 1. Trung bình mẫu (không dùng np.mean)
        self.mean_ = np.sum(X_data, axis=0) / N

        # 2. Chuẩn hóa tâm
        X_centered = X_data - self.mean_

        # 3. Ma trận hiệp phương sai mẫu (ddof=1)
        cov_matrix = (X_centered.T @ X_centered) / (N - 1)   # shape (d, d)

        # 4. Chéo hóa ma trận đối xứng thực → trị riêng và vector riêng
        #    np.linalg.eigh trả về trị riêng theo thứ tự TĂNG dần
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # Sắp xếp theo thứ tự GIẢM dần
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]   # shape (d, d)

        # 5. Chọn k thành phần đầu
        total_var = float(np.sum(eigenvalues))
        self.explained_variance_ = eigenvalues[: self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / total_var
        self.components_ = eigenvectors[:, : self.n_components]   # (d, k)

        return self

    # ------------------------------------------------------------------
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu dữ liệu X xuống không gian k chiều.

        Công thức: Z = (X - μ) Wₖ

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            np.ndarray: Shape (N, k).

        Raises:
            RuntimeError: Nếu chưa gọi fit().
        """
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Chưa gọi fit(). Hãy gọi pca.fit(X) trước.")
        return (X.astype(np.float64) - self.mean_) @ self.components_

    # ------------------------------------------------------------------
    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Tái tạo dữ liệu từ không gian k chiều về không gian gốc d chiều.

        Công thức: X̂ = Z Wₖᵀ + μ

        Args:
            Z (np.ndarray): Shape (N, k).

        Returns:
            np.ndarray: Shape (N, d).

        Raises:
            RuntimeError: Nếu chưa gọi fit().
        """
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Chưa gọi fit().")
        return Z.astype(np.float64) @ self.components_.T + self.mean_

    # ------------------------------------------------------------------
    def reconstruction_error(self, X: np.ndarray) -> float:
        """Tính sai số tái tạo trung bình bình phương (MSE).

        Công thức: MSE = (1 / N·d) ‖X - X̂‖_F²

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            float: Giá trị MSE.
        """
        Z = self.transform(X)
        X_hat = self.inverse_transform(Z)
        return float(np.mean((X.astype(np.float64) - X_hat) ** 2))


# ---------------------------------------------------------------------------
# Demo khi chạy trực tiếp
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(42)
    N = 300
    x1 = rng.normal(0, 2, size=N)
    x2 = rng.normal(0, 1.5, size=N)
    noise = rng.normal(0, 0.1, size=N)
    x3 = 1.5 * x1 - 0.5 * x2 + noise
    X = np.column_stack([x1, x2, x3])

    pca = CustomPCA(n_components=2).fit(X)
    Z = pca.transform(X)
    mse = pca.reconstruction_error(X)

    print("=" * 60)
    print("Chương 2 – Bài 2.2: Custom PCA")
    print("=" * 60)
    print(f"\nDữ liệu X: shape {X.shape}")
    print(f"Dữ liệu Z (đã chiếu): shape {Z.shape}")
    print(f"\nTrị riêng (explained variance): {pca.explained_variance_}")
    print(f"Tỷ lệ phương sai giải thích:    {pca.explained_variance_ratio_}")
    print(f"Tổng phương sai giải thích:      {pca.explained_variance_ratio_.sum():.6f}")
    print(f"\nMSE tái tạo: {mse:.6e}")
    W = pca.components_
    print(f"\nKiểm tính trực giao Wᵀ W ≈ I₂:\n{W.T @ W}")
