# Giải thích mã nguồn Chương 6 – từng hàm

Mỗi mục: công thức → ví dụ tính tay → oracle → độ phức tạp → giới hạn.
Oracle thư viện chỉ nằm trong `test_ch6.py`.

---

## `sample_mean_and_unbiased_var(x) -> (X̄, S'²)`

**Công thức.**

```text
X̄  = (1/n) Σ xᵢ
S'² = Σ (xᵢ − X̄)² / (n − 1)
```

**Ví dụ tay.** `x = [1,2,3,4]`: `X̄ = 2.5`;
`Σ(xᵢ−X̄)² = 2.25 + 0.25 + 0.25 + 2.25 = 5` → `S'² = 5/3 ≈ 1.667`.
Ca `n = 2`, `[1,3]` → `X̄ = 2`, `S'² = 2`.

**Oracle.** `test_sample_moments_manual_oracle`, `test_sample_moments_n2`,
`test_sample_variance_matches_numpy_oracle` (so `np.var(x, ddof=1)` – chỉ trong test).

**Độ phức tạp.** `O(n)`. **Giới hạn:** cần `n ≥ 2`; không xử lý trọng số.

---

## `confidence_interval_mean(x, confidence=0.95) -> (lower, upper)`

**Công thức.**

```text
SE = S'/√n
CI = [X̄ − t_{1−α/2, n−1}·SE,  X̄ + t_{1−α/2, n−1}·SE]
```

**Ví dụ tay.** `x = [1,2,3,4]`, `c = 0.95`, `df = 3`: `t_{0.975,3} = 3.18245`,
`SE = √(1.6667/4) = 0.6455`, margin `2.0543` → CI `[0.4457, 4.5543]`.

**Oracle.** `test_confidence_interval_matches_scipy_oracle` (so `t.interval` – chỉ trong
test), `test_confidence_interval_rejects_bad_input` (confidence ngoài `(0,1)`, mảng 2D,
`n < 2`, NaN).

**Độ phức tạp.** `O(n)`. **Giới hạn:** giả định mẫu xấp xỉ chuẩn; dữ liệu lệch mạnh thì
độ phủ thực tế khác 0.95.

---

## `simulate_ci_coverage(true_mu, true_sigma, n, M, confidence, seed) -> coverage`

**Công thức.**

```text
lặp M lần:
    sinh mẫu n giá trị N(true_mu, true_sigma²)
    tính CI
    đếm nếu CI chứa true_mu
coverage = số lần chứa / M
```

**Ví dụ tay.** Với `M = 1000`, `c = 0.95`, kỳ vọng `coverage ≈ 0.95`; sai số chuẩn của
ước lượng là `√(0.95·0.05/1000) ≈ 0.0069`, nên khoảng chấp nhận `[0.9365, 0.9635]`.
Demo cho `0.9520`.

**Oracle.** `test_coverage_is_reproducible_and_near_nominal` (cùng seed → cùng kết quả,
nằm trong `[0.93, 0.97]`), `test_coverage_n100_is_tight`, `test_coverage_rejects_bad_parameters`.

**Độ phức tạp.** `O(M·n)`. **Giới hạn:** kết quả phụ thuộc seed; không chứng minh độ phủ
cho mọi phân phối.

---

## `GaussianGenerativeClassifier`

**Công thức.**

```text
π̂ₖ = Nₖ/N
μ̂ₖ = (1/Nₖ) Σ_{yᵢ=k} xᵢ
Σ̂  = (1/N) Σₖ Σ_{yᵢ=k} (xᵢ−μ̂ₖ)(xᵢ−μ̂ₖ)ᵀ
scoreₖ(x) = log π̂ₖ − ½ (x−μ̂ₖ)ᵀ Σ̂⁺ (x−μ̂ₖ)
P(Cₖ|x) = softmax_k(score)
```

`Σ̂⁺` là pseudo-inverse (`np.linalg.pinv`, được phép); Log-Sum-Exp tránh tràn số.

**Ví dụ tay.** `X = [[0],[1],[10],[11]]`, `y = [0,0,1,1]`:

```text
π̂₀ = π̂₁ = 0.5
μ̂₀ = 0.5, μ̂₁ = 10.5
Σ̂ = (0.25 + 0.25 + 0.25 + 0.25)/4 = 0.25
```

Với `x = 0`: `score₀ = log 0.5 − ½·(0.5)²/0.25 = log 0.5 − 0.5`;
`score₁ = log 0.5 − ½·(10.5)²/0.25` rất âm → `P(C₀|x) ≈ 1`.

**Oracle.** `test_gaussian_classifier_manual_mle`, `test_gaussian_classifier_predictions_and_probabilities`,
`test_gaussian_classifier_keeps_string_labels`, `test_gaussian_classifier_refit_resets_state`,
`test_gaussian_classifier_singular_covariance`, `test_gaussian_classifier_validation`.

**Độ phức tạp.** `fit O(N·d² + d³)`, `predict O(N·K·d²)`. **Giới hạn:** hiệp phương sai
chung (LDA) – bỏ qua khác biệt hình dạng giữa các lớp; `pinv` che giấu suy biến thay vì
báo lỗi.

---

## `MAPRidgeRegression(alpha=1.0)`

**Công thức.**

```text
ŵ = (XᵀX + αI)⁻¹ Xᵀy
```

Giải `(XᵀX + αI) w = Xᵀy` bằng Gauss–Jordan (`rref_and_pivots`), không gọi `np.linalg.solve`.

**Ví dụ tay.** `X = I₂`, `y = [3,4]`, `α = 1`:

```text
XᵀX + αI = [[2,0],[0,2]] → ŵ = [1.5, 2]
```

`α` càng lớn, `ŵ` càng co về 0. `α = 0` + `XᵀX` suy biến → `ValueError`.

**Oracle.** `test_ridge_matches_solve_oracle` (so `np.linalg.solve` – chỉ trong test),
`test_ridge_large_alpha_shrinks_weights`, `test_ridge_rejects_invalid_alpha`,
`test_ridge_alpha_zero_singular_raises`, `test_ridge_predict_validation`,
`test_ridge_does_not_mutate_input`.

**Độ phức tạp.** `O(N·d² + d³)`. **Giới hạn:** không có intercept; cần chuẩn hoá đặc
trưng nếu thang đo khác nhau.

---

## `poisson_mle(x) -> λ̂`

**Công thức.** `ℓ(λ) = Σ(xᵢ log λ − λ − log xᵢ!)`; đạo hàm bằng 0 cho `λ̂ = x̄`.

**Ví dụ tay.** `x = [0,1,2,3,4]` → `λ̂ = 10/5 = 2`.

**Oracle.** `test_poisson_mle_manual_oracle`, `test_poisson_mle_matches_numpy_oracle`
(so `np.mean`), `test_poisson_rejects_bad_samples` (âm, không nguyên, `n < 2`, NaN).

**Độ phức tạp.** `O(n)`. **Giới hạn:** chỉ hợp số đếm; `λ̂` có thể bằng 0.

---

## `poisson_fisher_information(lam, n) -> I(λ)`

**Công thức.** `I(λ) = n/λ` (vì `Var(X) = λ` và `n` quan sát độc lập).

**Ví dụ tay.** `λ = 2`, `n = 5` → `I = 2.5`; `SE(λ̂) = 1/√I = √(λ/n) = 0.6325`.

**Oracle.** `test_poisson_mle_manual_oracle` (giá trị tay), validation trong
`test_poisson_rejects_bad_samples` (`λ ≤ 0`, `n < 1`).

**Độ phức tạp.** `O(1)`. **Giới hạn:** công thức tiệm cận, chỉ đúng khi `λ > 0`.

---

## `poisson_wald_ci(x, confidence=0.95) -> (lower, upper)`

**Công thức.**

```text
SE = √(λ̂/n)
z  = Φ⁻¹(1 − (1−c)/2)
CI = [max(0, λ̂ − z·SE), λ̂ + z·SE]
```

**Ví dụ tay.** `x = [0,1,2,3,4]`: `λ̂ = 2`, `SE = √(2/5) = 0.6325`, `z = 1.95996`
→ CI `[0.760, 3.240]`.

**Oracle.** `test_poisson_wald_ci_matches_formula_oracle` (công thức tay), biên `λ̂ = 0`
và confidence sai trong `test_poisson_rejects_bad_samples`.

**Độ phức tạp.** `O(n)`. **Giới hạn:** xấp xỉ chuẩn kém khi `λ̂` nhỏ; `λ̂ = 0` không có CI
Wald nên hàm ném `ValueError`.

---

## `bernoulli_map(y, alpha=1.0, beta=1.0) -> dict`

**Công thức.**

```text
s = Σ yᵢ,  α' = α + s,  β' = β + n − s
mean = α'/(α'+β')
MAP  = (α'−1)/(α'+β'−2)   nếu α'>1 và β'>1
       0.5                 nếu α'≤1 và β'≤1
       0 / 1               nếu chỉ một phía ≤ 1
```

**Ví dụ tay.** `y = [1,1,0]`, `α = β = 1`: `s = 2`, `α' = 3`, `β' = 2`,
`mean = 3/5 = 0.6`, `MAP = 2/3 ≈ 0.667`.

**Oracle.** `test_bernoulli_map_manual_oracle`, `test_bernoulli_map_boundary_modes`
(`y` toàn 1 → MAP 1; toàn 0 → MAP 0), `test_bernoulli_validation`.

**Độ phức tạp.** `O(n)`. **Giới hạn:** khi cả hai tham số hậu nghiệm `≤ 1`, mode không
xác định – quy ước trả `0.5` phải nêu rõ khi bảo vệ.

---

## `bernoulli_credible_interval(y, alpha=1.0, beta=1.0, confidence=0.95)`

**Công thức.** `[Beta.ppf((1−c)/2; α',β'), Beta.ppf((1+c)/2; α',β')]`.

**Ví dụ tay.** `y = [1,1,0]`, `α = β = 1` → `Beta(3,2)`; phân vị 2.5% và 97.5% là
`0.1941` và `0.9324` → CI `[0.1941, 0.9324]`.

**Oracle.** `test_bernoulli_credible_interval_matches_beta_oracle` (so
`scipy.stats.beta.interval` – chỉ trong test), `test_bernoulli_validation`.

**Độ phức tạp.** `O(n)` (chi phí chính là `ppf`). **Giới hạn:** credible interval là
khoảng hậu nghiệm, **không** phải khoảng tin cậy tần suất – không diễn giải sai khi bảo vệ.
