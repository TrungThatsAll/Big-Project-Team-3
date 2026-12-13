# Giải thích mã nguồn Chương 2 – từng hàm

Mỗi mục: công thức → ví dụ tính tay → oracle kiểm chứng → độ phức tạp → giới hạn.
Oracle thư viện chỉ xuất hiện trong `test_ch2.py`, không trong mã nguồn.

---

## `rref_and_pivots(A, tol=1e-10) -> (RREF, pivots)`

**Công thức.** Khử Gauss–Jordan có partial pivoting:

```text
với mỗi cột c:
    chọn hàng r có |M[r, c]| lớn nhất trong M[row:, c]
    nếu |M[r, c]| < tol: bỏ qua cột (biến tự do)
    đổi hàng row ↔ r; chia hàng row cho M[row, c] để pivot = 1
    khử mọi hàng khác: M[i] -= M[i, c] * M[row]
```

`pivots` là danh sách chỉ số cột trụ. Cuối cùng mọi phần tử `< tol` được đặt về 0.

**Ví dụ tay.** `A = [[1,2,3],[4,5,6]]`:

- Cột 0: pivot lớn nhất ở hàng 1 (`4`); đổi hàng, chia → hàng 0 = `[1, 1.25, 1.5]`.
- Khử hàng 1 → `[0, −0.75, −1.5]`; chuẩn hoá → `[0, 1, 2]`.
- Khử ngược hàng 0 → `[1, 0, −1]`.
- Kết quả `[[1,0,−1],[0,1,2]]`, `pivots = [0, 1]`.

**Oracle.** `test_rref_manual_oracle` so đúng ma trận trên; `test_rref_pivots_match_matrix_rank`
so `len(pivots)` với `np.linalg.matrix_rank` (chỉ trong test).

**Độ phức tạp.** `O(m·n·min(m,n))`. **Giới hạn:** pivot nhỏ hơn `tol` bị coi là 0
nên hạng có thể bị đánh giá thấp; không có cân bằng hàng (scaling).

---

## `inverse_matrix(P, tol=1e-10) -> P⁻¹`

**Công thức.** RREF trên ma trận bổ sung `[P | I]`. Nếu RREF đưa được khối trái về `I`
thì khối phải là `P⁻¹`.

**Ví dụ tay.** `P = [[4,7],[2,6]]` → `[P|I]` → `[I | [[0.6,−0.7],[−0.2,0.4]]]`.
Kiểm tra `P @ P⁻¹ = I`.

**Oracle.** `test_inverse_oracle_and_identity` (tính tay + nhân lại ra `I`), `test_inverse_rejects_singular`.

**Điều kiện suy biến.** `pivots != list(range(n))` → `ValueError`. Đây là bản sửa lỗi:
điều kiện cũ `len(pivots) < n` không bao giờ đúng trên `[P | I]` vì ma trận luôn có đủ
`n` cột trụ (pivot có thể rơi vào khối `I`).

**Độ phức tạp.** `O(n³)`. **Giới hạn:** kém ổn định hơn phân rã LU/QR; chỉ dùng cho ma
trận nhỏ trong bài học.

---

## `analyze_polynomial_derivative() -> dict`

**Công thức.** Với `f(xʲ) = j·xʲ⁻¹` trong cơ sở chính tắc:

```text
A[i, j] = j nếu i = j-1, ngược lại 0        (3×4)
Im(f)  = span các cột trụ của A
Ker(f) = {vector tự do từ RREF}
dim Im + dim Ker = 4
P₁ = fliplr(I₄), P₂ = fliplr(I₃), A' = P₂⁻¹ A P₁
```

**Ví dụ tay.**

```text
A  = [[0,1,0,0],        A' = [[3,0,0,0],
      [0,0,2,0],              [0,2,0,0],
      [0,0,0,3]]              [0,0,1,0]]
dim Im = 3, dim Ker = 1, Ker = span{(1,0,0,0)}  (đa thức hằng)
```

**Oracle.** `test_derivative_map_ground_truth` kiểm tra `A` đúng, cơ sở ảnh/hạt nhân,
`dim Im + dim Ker = 4`, và `A'` đúng. Ngoài ra test xác nhận `P₁, P₂` khả nghịch.

**Độ phức tạp.** `O(1)` cho bài toán cố định (chi phí chính là một lần RREF 3×7).

---

## `symmetric_eigh(A, tol=1e-12, max_sweeps=100) -> (eigenvalues, eigenvectors)`

**Công thức.** Phép quay Jacobi triệt tiêu từng `a_pq` ngoài đường chéo:

```text
θ  = 0.5 · atan2(2·a_pq, a_qq − a_pp)
c, s = cos θ, sin θ
A ← Jᵀ A J,  V ← V J
```

Lặp đến khi `max|a_pq| ≤ tol`, sau đó sắp trị riêng **giảm dần**.

**Ví dụ tay.** `A = [[2,0],[0,3]]` đã chéo → trị riêng `[3,2]`, vector riêng tương ứng
`e₂, e₁` (đổi thứ tự do sắp xếp). Với `A = [[1,1],[1,2]]`:

```text
tr = 3, det = 1 → λ = (3 ± √5)/2 ≈ 2.618, 0.382
```

**Oracle.** `test_pca_eigenvalues_match_numpy_oracle` so `np.linalg.eigh` (chỉ trong
test); `test_pca_components_orthonormal_and_full_rank_reconstructs` kiểm `VᵀV = I`.

**Độ phức tạp.** `O(n³)` mỗi vòng quét, thường hội tụ sau vài vòng. **Giới hạn:** chỉ
ma trận thực đối xứng; nếu hết `max_sweeps` vẫn chưa đạt `tol` thì trả kết quả gần đúng
(không báo lỗi) – đây là điểm phải nêu khi bảo vệ.

---

## `CustomPCA(n_components)`

**Công thức.**

```text
μ = (1/N) Σ xᵢ
C = (X−μ)ᵀ(X−μ)/(N−1)
C = V Λ Vᵀ  (Jacobi)
W = V[:, :k]           (k vector riêng lớn nhất)
Z = (X−μ) W
X̂ = Z Wᵀ + μ
MSE = (1/(N·d)) ‖X−X̂‖²_F
```

**Ví dụ tay.** `X = [[1,1],[2,2],[3,3]]`, `k=1`: `μ = (2,2)`, phương sai theo hướng
`(1,1)/√2` là `2`, hướng vuông góc là `0`; `Z` là hình chiếu 1 chiều, tái tạo lại đúng
đường thẳng → MSE `0`. **Dữ liệu hằng** → tổng phương sai `0` → tỷ lệ phương sai trả `0`
thay vì chia 0.

**Oracle.** `test_pca_manual_1d_projection` (tính tay), `test_pca_eigenvalues_match_numpy_oracle`,
`test_pca_constant_data_ratio_is_zero`, `test_pca_transform_requires_fit_and_matching_dim`.

**Độ phức tạp.** `fit O(N·d² + d³)`, `transform O(N·d·k)`. **Giới hạn:** giả định quan hệ
tuyến tính; Jacobi chỉ hợp ma trận đối xứng; không tự chuẩn hoá đơn vị (dữ liệu lệch
thang đo sẽ chi phối thành phần chính).

---

## `modified_gram_schmidt(A, tol=1e-12) -> (Q, R)`

**Công thức.**

```text
vⱼ = aⱼ − Σ_{i<j} ⟨aⱼ, qᵢ⟩ qᵢ
trực giao hoá lại: vⱼ ← vⱼ − Σ_{i<j} ⟨vⱼ, qᵢ⟩ qᵢ
rⱼⱼ = ‖vⱼ‖₂,  qⱼ = vⱼ/rⱼⱼ,  rᵢⱼ = ⟨aⱼ, qᵢ⟩
```

**Ví dụ tay.** `A = [[3,4],[0,5]]`: cột 1 đã đơn vị → `q₁ = (1,0)`;
`r₁₂ = 4`, `v₂ = (4,5) − 4·(1,0) = (0,5)` → `q₂ = (0,1)`, `r₂₂ = 5`.
Vậy `Q = I`, `R = A`.

**Oracle.** `test_gram_schmidt_manual_oracle`, `test_gram_schmidt_properties_and_numpy_oracle`
(`A = QR`, `QᵀQ = I`, `R` tam giác trên, `diag(R) > 0`, so `|R|` với `np.linalg.qr`),
`test_gram_schmidt_edge_cases` (cột phụ thuộc, cột 0, `m < n`, NaN).

**Độ phức tạp.** `O(m·n²)`. **Giới hạn:** vẫn mất trực giao với ma trận rất xấu
(condition number lớn); hai lượt trực giao chỉ giảm chứ không loại bỏ.

---

## `least_squares_qr(A, b, tol=1e-12) -> x`

**Công thức.** `A = QR` → `min‖Ax − b‖₂ ⇔ Rx = Qᵀb` (vì `Q` trực chuẩn).

**Ví dụ tay.** `A = [[1,0],[0,1],[1,1]]`, `b = [1,2,3]`: nghiệm đúng `x = (1,2)` vì
`b` nằm trong không gian cột; thay thế lùi cho `x₂ = 3 − 1 = 2`, `x₁ = 1`.

**Oracle.** `test_least_squares_qr_matches_lstsq_oracle` so `np.linalg.lstsq` (chỉ trong test).

**Độ phức tạp.** `O(m·n²)`. **Giới hạn:** cần hạng đầy đủ theo cột; nếu không, dùng
pseudo-inverse (không có trong bài này).

---

## `cholesky(A, tol=1e-12) -> L`

**Công thức.**

```text
lⱼⱼ = √(aⱼⱼ − Σ_{k<j} lⱼₖ²)
lᵢⱼ = (aᵢⱼ − Σ_{k<j} lᵢₖ lⱼₖ) / lⱼⱼ      (i > j)
```

**Ví dụ tay.** `A = [[4,2],[2,3]]`:

```text
l₁₁ = √4 = 2
l₂₁ = 2/2 = 1
l₂₂ = √(3 − 1²) = √2
L = [[2,0],[1,√2]]
```

**Oracle.** `test_cholesky_manual_oracle` (đúng `L` trên), `test_cholesky_matches_numpy_oracle`
(so `np.linalg.cholesky`), biên: không đối xứng, `[[1,2],[2,1]]` (trị riêng âm), 1×1, NaN.

**Độ phức tạp.** `O(n³)`. **Giới hạn:** “xác định dương” được kiểm bằng pivot `> tol`,
đây là tiêu chí số học; ma trận gần suy biến phụ thuộc mạnh vào `tol`.

---

## `solve_cholesky(A, b, tol=1e-12) -> x`

**Công thức.** `A = LLᵀ`; giải `Ly = b` (thay thế tiến) rồi `Lᵀx = y` (thay thế lùi).

**Ví dụ tay.** `A = [[4,2],[2,3]]`, `b = [10,8]`:

```text
Ly = b:  y₁ = 10/2 = 5,  y₂ = (8 − 1·5)/√2 = 3/√2
Lᵀx = y: x₂ = (3/√2)/√2 = 1.5,  x₁ = (5 − 1·1.5)/2 = 1.75
```

**Oracle.** `test_solve_cholesky_matches_numpy_oracle` so `np.linalg.solve` và residual
`‖Ax − b‖ ≈ 0`.

**Độ phức tạp.** `O(n³)`. **Giới hạn:** chỉ dùng khi `A` đối xứng xác định dương; nếu
không, kết quả không có nghĩa.
