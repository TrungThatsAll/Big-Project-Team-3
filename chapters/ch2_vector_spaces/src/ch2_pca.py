"""
Chương 2 – Bài 2.2: Cài đặt PCA (Principal Component Analysis) từ đầu

Công thức:
    1. Mean centering: X̃ = X - μ,  μ = (1/N) Σ xᵢ
    2. Ma trận hiệp phương sai mẫu: Σ = X̃ᵀ X̃ / (N-1)
    3. Chéo hóa: Σ = V Λ Vᵀ  (dùng phép quay Jacobi tự cài)
    4. Chiếu: Z = X̃ Wₖ,  Wₖ ∈ R^{d×k} gồm k vector riêng lớn nhất
    5. Tái tạo: X̂ = Z Wₖᵀ + μ
    6. MSE = (1 / N·d) ‖X - X̂‖_F²

Tuân thủ RULES.md:
  - Không dùng np.cov, sklearn.decomposition.PCA trong src/
  - Không dùng np.linalg.*; chéo hóa bằng phép quay Jacobi tự cài
  - Luôn kiểm tra ndim, shape; không mutate đầu vào
"""

import numpy as np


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


def symmetric_eigh(
    A: np.ndarray,
    tol: float = 1e-12,
    max_sweeps: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Chéo hóa ma trận đối xứng thực bằng phép quay Jacobi; O(n^3)/vòng.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
        Ma trận đối xứng thực.
    tol : float
        Ngưỡng coi phần tử ngoài đường chéo là 0.
    max_sweeps : int
        Số vòng quét tối đa.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (trị riêng giảm dần shape (n,), vector riêng shape (n, n)).

    Raises
    ------
    ValueError
        Nếu A không vuông, không đối xứng hoặc chứa NaN/inf.
    """
    arr = _as_2d_finite(A, "A")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"A phải là ma trận vuông, nhận shape={arr.shape}.")
    if not np.allclose(arr, arr.T, atol=tol, rtol=0.0):
        raise ValueError("A phải là ma trận đối xứng.")

    n = arr.shape[0]
    V = np.eye(n, dtype=np.float64)

    for _ in range(max_sweeps):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off = max(off, abs(arr[p, q]))
        if off <= tol:
            break

        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = arr[p, q]
                if abs(apq) <= tol:
                    continue

                phi = 0.5 * np.arctan2(2.0 * apq, arr[q, q] - arr[p, p])
                c = float(np.cos(phi))
                s = float(np.sin(phi))
                app = arr[p, p]
                aqq = arr[q, q]

                arr[p, p] = c * c * app - 2.0 * c * s * apq + s * s * aqq
                arr[q, q] = s * s * app + 2.0 * c * s * apq + c * c * aqq
                arr[p, q] = arr[q, p] = 0.0

                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = arr[k, p]
                    akq = arr[k, q]
                    arr[k, p] = arr[p, k] = c * akp - s * akq
                    arr[k, q] = arr[q, k] = s * akp + c * akq

                vp = V[:, p].copy()
                vq = V[:, q].copy()
                V[:, p] = c * vp - s * vq
                V[:, q] = s * vp + c * vq

    eigenvalues = np.diag(arr).copy()
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    V = V[:, order]

    # Chuẩn hóa dấu để kết quả lặp lại được.
    for j in range(n):
        idx = int(np.argmax(np.abs(V[:, j])))
        if V[idx, j] < 0:
            V[:, j] = -V[:, j]

    return eigenvalues, V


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
        if (
            not isinstance(n_components, (int, np.integer))
            or isinstance(n_components, bool)
            or n_components < 1
        ):
            raise ValueError("n_components phải là số nguyên >= 1.")
        self.n_components = int(n_components)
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
        X_data = _as_2d_finite(X)
        N, d = X_data.shape
        if self.n_components > d:
            raise ValueError(f"n_components={self.n_components} > số chiều d={d}.")
        if N < 2:
            raise ValueError("Cần ít nhất 2 mẫu để tính hiệp phương sai.")

        # 1. Trung bình mẫu (không dùng np.mean)
        self.mean_ = np.sum(X_data, axis=0) / N

        # 2. Chuẩn hóa tâm
        X_centered = X_data - self.mean_

        # 3. Ma trận hiệp phương sai mẫu (ddof=1)
        cov_matrix = (X_centered.T @ X_centered) / (N - 1)   # shape (d, d)

        # 4. Chéo hóa ma trận đối xứng thực bằng Jacobi tự cài
        eigenvalues, eigenvectors = symmetric_eigh(cov_matrix)

        # 5. Chọn k thành phần đầu
        total_var = float(np.sum(eigenvalues))
        self.explained_variance_ = eigenvalues[: self.n_components]
        if total_var <= 0.0:
            self.explained_variance_ratio_ = np.zeros(
                self.n_components, dtype=np.float64
            )
        else:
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
        X_data = _as_2d_finite(X)
        if X_data.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"X có {X_data.shape[1]} chiều, cần {self.mean_.shape[0]} chiều."
            )
        return (X_data - self.mean_) @ self.components_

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
        Z_data = _as_2d_finite(Z, "Z")
        if Z_data.shape[1] != self.components_.shape[1]:
            raise ValueError(
                f"Z có {Z_data.shape[1]} chiều, cần {self.components_.shape[1]} chiều."
            )
        return Z_data @ self.components_.T + self.mean_

    # ------------------------------------------------------------------
    def reconstruction_error(self, X: np.ndarray) -> float:
        """Tính sai số tái tạo trung bình bình phương (MSE).

        Công thức: MSE = (1 / N·d) ‖X - X̂‖_F²

        Args:
            X (np.ndarray): Shape (N, d).

        Returns:
            float: Giá trị MSE.
        """
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Chưa gọi fit().")
        X_data = _as_2d_finite(X)
        if X_data.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"X có {X_data.shape[1]} chiều, cần {self.mean_.shape[0]} chiều."
            )
        Z = self.transform(X_data)
        X_hat = self.inverse_transform(Z)
        return float(np.mean((X_data - X_hat) ** 2))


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
