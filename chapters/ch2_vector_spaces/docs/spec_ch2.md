# SPEC – Chương 2: Không gian vector & Ánh xạ tuyến tính

Phạm vi: `ch2_polynomial_derivative.py` (Bài 2.1), `ch2_pca.py` (Bài 2.2),
`ch2_gram_schmidt.py` (Bài 2.3), `ch2_cholesky.py` (Bài 2.4).
Quy ước: mọi mảng đầu vào là số thực, không mutate, `tol` mặc định `1e-10`.

## Bài 2.1 – Ánh xạ đạo hàm `f: P3[x] → P2[x]`, `f(p) = p'`

Cơ sở chính tắc `B1 = {1, x, x², x³}`, `B2 = {1, x, x²}`.
Ma trận `A ∈ R^{3×4}` với `A[j-1, j] = j` cho `j = 1, 2, 3`, các phần tử khác bằng 0:

```text
A = [[0, 1, 0, 0],
     [0, 0, 2, 0],
     [0, 0, 0, 3]]
```

### API

| Hàm | Vào | Ra |
|---|---|---|
| `rref_and_pivots(A, tol)` | ma trận `(m, n)` | `(RREF (m,n), pivots: list[int])` |
| `inverse_matrix(P, tol)` | ma trận vuông `(n, n)` | `P⁻¹ (n, n)` |
| `analyze_polynomial_derivative()` | – | dict: `A, im_basis, ker_basis, dim_im, dim_ker, P1, P2, A_prime` |

Ràng buộc:
- `A` phải 2D hữu hạn; `P` phải vuông; ném `ValueError` nếu không.
- `inverse_matrix` ném `ValueError` khi `P` suy biến (`len(pivots) < n`).
- Không dùng `np.linalg.inv`, `np.linalg.matrix_rank`, `scipy.linalg.null_space`.
- Độ phức tạp: RREF `O(m·n·min(m,n))`, nghịch đảo `O(n³)`.

### Oracle & edge cases

Oracle (dùng trong `test_ch2.py`, không dùng trong source):
- Tính tay RREF/nghịch đảo với ma trận 2×2, 3×3.
- `len(pivots) == np.linalg.matrix_rank(A)`; `P @ P⁻¹ ≈ I`.
- `A @ ker_basis ≈ 0`; `dim(Im) + dim(Ker) = 4`.
- `A_prime` tính tay = `[[3,0,0,0],[0,2,0,0],[0,0,1,0]]`.

Edge cases bắt buộc: ma trận 1×1, ma trận suy biến, ma trận cần đổi hàng (pivot đầu = 0),
ma trận chữ nhật, NaN/inf, input không đổi sau khi gọi.

## Bài 2.2 – PCA tự cài

Cho `X ∈ R^{N×d}`, `k = n_components`, `2 ≤ N`:

```text
μ = (1/N) Σᵢ xᵢ
Σ = (X - μ)ᵀ (X - μ) / (N - 1)        [ddof = 1]
Σ = V Λ Vᵀ                            [Jacobi tự cài, λ giảm dần]
Z = (X - μ) Wₖ                        [Wₖ = k vector riêng đầu, (d, k)]
X̂ = Z Wₖᵀ + μ
MSE = (1 / (N·d)) ‖X - X̂‖_F²
explained_variance_ratio = λ₁..λₖ / Σλ
```

### API

| Hàm | Vào | Ra |
|---|---|---|
| `symmetric_eigh(A, tol, max_sweeps)` | ma trận đối xứng `(n, n)` | `(eigenvalues giảm dần (n,), V (n, n))` |
| `CustomPCA(n_components).fit(X)` | `X (N, d)` | `self` |
| `.transform(X)` | `X (N, d)` | `Z (N, k)` |
| `.inverse_transform(Z)` | `Z (N, k)` | `X̂ (N, d)` |
| `.reconstruction_error(X)` | `X (N, d)` | `float` |

Thuộc tính sau `fit`: `mean_ (d,)`, `components_ (d, k)`,
`explained_variance_ (k,)`, `explained_variance_ratio_ (k,)`.

Ràng buộc:
- **Cấm** `np.linalg.eig`, `np.linalg.eigh`, `np.linalg.norm`, `np.linalg.qr`,
  `np.linalg.cholesky`, `np.cov`, `sklearn.decomposition.PCA`.
- `symmetric_eigh` ném `ValueError` nếu không vuông, không đối xứng (sai số `tol`), hoặc NaN/inf.
- `n_components` nguyên `1 ≤ k ≤ d`; `X` 2D, khác rỗng, hữu hạn, `N ≥ 2`.
- `transform`/`inverse_transform`/`reconstruction_error` kiểm tra đã `fit` và đúng số chiều.
- Dữ liệu hằng (`Σλ = 0`): `explained_variance_ratio_` toàn 0 (không chia 0).
- Độ phức tạp: Jacobi `O(sweeps · n³)`, `fit` `O(N·d² + d³)`.

### Oracle & edge cases

Oracle:
- Ví dụ tính tay: `X = [[1,1],[2,2],[3,3]]`, `k=1` → `μ=[2,2]`, `λ=[2]`, ratio `[1]`.
- So `λ` với `np.linalg.eigh` trên ma trận hiệp phương sai (chỉ trong test).
- `WᵀW ≈ Iₖ`; `k = d` → `MSE ≈ 0`; `transform` rồi `inverse_transform` khớp công thức.

Edge cases: dữ liệu hằng, `N=1`, `k=0`, `k>d`, `X` 1D, NaN/inf, gọi `transform` trước `fit`,
input không đổi sau khi gọi.

## Bài 2.3 – Gram–Schmidt & phân rã QR

Cho `A ∈ R^{m×n}`, `m ≥ n`, các cột độc lập tuyến tính:

```text
vⱼ = aⱼ - Σ_{i<j} ⟨aⱼ, qᵢ⟩ qᵢ
rⱼⱼ = ‖vⱼ‖₂ ,  qⱼ = vⱼ / rⱼⱼ
A = Q R,  QᵀQ = Iₙ,  R tam giác trên, diag(R) > 0
Bình phương tối thiểu: min‖Ax-b‖₂ → R x = Qᵀb
```

| API | Vào | Ra |
|---|---|---|
| `modified_gram_schmidt(A, tol)` | `A (m,n)`, `m≥n` | `(Q (m,n), R (n,n))` |
| `least_squares_qr(A, b, tol)` | `A (m,n)`, `b (m,)` | `x (n,)` |

Ràng buộc:
- **Cấm** `np.linalg.norm/qr`, `np.linalg.eigh`, `scipy.linalg.*`.
- Trực giao hóa lại 1 lần để giảm mất trực giao do làm tròn.
- Ném `ValueError` khi `m<n`, cột phụ thuộc tuyến tính (`‖vⱼ‖ ≤ tol`), shape/NaN sai.
- Độ phức tạp `O(m·n²)`.

Oracle: tính tay `A=[[3,4],[0,5]]` → `Q=I`, `R=A`; `A=QR`, `QᵀQ=I`, `R` tam giác trên;
`|R|` so `np.linalg.qr`; nghiệm so `np.linalg.lstsq`.
Edge cases: cột phụ thuộc, cột 0, `m<n`, `b` sai shape, NaN, input bất biến.

## Bài 2.4 – Cholesky & giải hệ xác định dương

Cho `A ∈ R^{n×n}` đối xứng xác định dương:

```text
A = L Lᵀ,  lⱼⱼ = √(aⱼⱼ - Σ_{k<j} lⱼₖ²)
lᵢⱼ = (aᵢⱼ - Σ_{k<j} lᵢₖ lⱼₖ) / lⱼⱼ        (i > j)
Giải: L y = b (tiến), Lᵀ x = y (lùi)
```

| API | Vào | Ra |
|---|---|---|
| `cholesky(A, tol)` | `A (n,n)` SPD | `L (n,n)` tam giác dưới |
| `solve_cholesky(A, b, tol)` | `A (n,n)`, `b (n,)` | `x (n,)` |

Ràng buộc:
- **Cấm** `np.linalg.cholesky/solve/inv`.
- Ném `ValueError` khi A không vuông, không đối xứng (`tol`), pivot ≤ `tol`, NaN/inf.
- Độ phức tạp `O(n³)`.
- `tol` là quyết định số học: SPD theo nghĩa kiểm tra được, không phải chứng minh toán học.

Oracle: tính tay `A=[[4,2],[2,3]]` → `L=[[2,0],[1,√2]]`; `LLᵀ=A`;
so `np.linalg.cholesky`, nghiệm so `np.linalg.solve`; 1×1; input bất biến.

## Dung sai kiểm thử

- So sánh số: `atol=1e-8`, `rtol=1e-6` (riêng QR/Cholesky dùng `atol=1e-10` cho ma trận nhỏ).
- Mọi dữ liệu ngẫu nhiên dùng `np.random.default_rng(seed)`.
- `np.linalg.*` chỉ xuất hiện trong `test_ch2.py`, không trong source.

