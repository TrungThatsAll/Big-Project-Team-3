# SPEC – Chương 6: Đặc trưng mẫu & Ước lượng

Phạm vi: `ch6_confidence_interval.py` (Bài 6.1), `ch6_mle_map.py` (Bài 6.2),
`ch6_poisson_mle.py` (Bài 6.3), `ch6_bernoulli_map.py` (Bài 6.4).
Quy ước: mảng đầu vào là số thực, không mutate, seed cố định khi có ngẫu nhiên.

## Bài 6.1 – Khoảng tin cậy cho μ và độ phủ Monte Carlo

Cho mẫu `x₁..xₙ`:

```text
X̄  = (1/n) Σ xᵢ
S'² = Σ(xᵢ - X̄)² / (n - 1)                     [ddof = 1]
CI_{1-α} = X̄ ± t_{1-α/2, n-1} · S'/√n          [σ chưa biết]
```

### API

| Hàm | Vào | Ra |
|---|---|---|
| `sample_mean_and_unbiased_var(x)` | mảng 1D, `n ≥ 2` | `(X̄, S'²)` |
| `confidence_interval_mean(x, confidence=0.95)` | mảng 1D, `confidence ∈ (0,1)` | `(lower, upper)` |
| `simulate_ci_coverage(true_mu, true_sigma, n, M, confidence, seed)` | tham số mô phỏng | `float` độ phủ |

Ràng buộc:
- **Cấm** `np.var`, `np.cov`, `np.polyfit`, `np.linalg.lstsq`, `scipy.stats.t.interval`,
  `scipy.stats.norm.fit`, `sklearn`.
- **Được phép** `scipy.stats.t.ppf` để lấy phân vị Student (RULES chỉ cấm `t.interval`).
- `x` 1D hữu hạn, `n ≥ 2`; `confidence ∈ (0,1)`; `n ≥ 2`, `M ≥ 1`, `true_sigma > 0`;
  ném `ValueError` với thông báo rõ ràng.
- Độ phức tạp: `O(n)` cho mean/var/CI, `O(M·n)` cho mô phỏng.

### Oracle & edge cases

Oracle (chỉ trong `test_ch6.py`):
- Tính tay `x = [1,2,3,4]` → `X̄ = 2.5`, `S'² = 5/3`.
- `np.var(x, ddof=1)` cho phương sai.
- `scipy.stats.t.interval(confidence, n-1, loc=X̄, scale=S'/√n)` cho CI.
- Độ phủ lý thuyết `≈ confidence ± 1.96·√(p(1-p)/M)` với seed cố định.

Edge cases: `n=1`, mảng 2D, NaN/inf, `confidence = 0/1/1.2`, `M = 0`, `sigma ≤ 0`,
input không đổi sau khi gọi.

## Bài 6.2 – Gaussian Generative Classifier (MLE) & Ridge (MAP)

### Phần A – `GaussianGenerativeClassifier`

```text
π̂ₖ = Nₖ / N
μ̂ₖ = (1/Nₖ) Σ_{yᵢ=k} xᵢ
Σ̂  = (1/N) Σₖ Σ_{yᵢ=k} (xᵢ - μ̂ₖ)(xᵢ - μ̂ₖ)ᵀ     [dùng chung]
log P(Cₖ|x) ∝ log π̂ₖ - ½ (x-μ̂ₖ)ᵀ Σ̂⁺ (x-μ̂ₖ)     [Log-Sum-Exp]
```

- `fit(X, y)` → `self`; `classes_`, `priors_`, `means_` khóa theo **nhãn gốc** (int/float/str),
  `cov_ (d,d)`, `cov_inv_` là pseudo-inverse `np.linalg.pinv` (được phép ở Ch6).
- `predict_proba(X)` → `(N, K)`, mỗi hàng tổng 1; `predict(X)` → `(N,)`.
- `fit` reset toàn bộ state cũ (refit an toàn); `X` 2D hữu hạn, `y` 1D cùng `N`.
- `predict*` ném `RuntimeError` nếu chưa fit, `ValueError` nếu sai số chiều.

### Phần B – `MAPRidgeRegression`

```text
ŵ_MAP = (XᵀX + αI)⁻¹ Xᵀy        [α = σ²/τ², prior w ~ N(0, τ²I)]
```

- `alpha ≥ 0` hữu hạn; giải bằng RREF tái sử dụng `rref_and_pivots` từ Chương 2.
- `fit(X, y)` → `self`, reset `coef_`; `predict(X)` → `(N,)`.
- Ném `ValueError` khi `α = 0` và `XᵀX` suy biến (không có nghiệm duy nhất),
  hoặc `X`/`y` sai shape/NaN/inf.
- `predict` ném `RuntimeError` nếu chưa fit.

### Oracle & edge cases

Oracle (chỉ trong `test_ch6.py`):
- Phân loại 2 lớp tính tay: `X = [[0],[0],[10],[10]]`, `y = [0,0,1,1]` → `μ̂₀=0`, `μ̂₁=10`.
- `predict_proba` tổng hàng = 1; dự đoán đúng trên dữ liệu tách rời.
- Ridge so `np.linalg.solve(XᵀX + αI, Xᵀy)`; `α → ∞` kéo `‖w‖` về 0.

Edge cases: covariance suy biến (đặc trưng trùng nhau), refit đổi số lớp, nhãn chuỗi/float,
`α = 0` + ma trận hạng thiếu, `α < 0`, `α = inf`, predict trước fit, sai số chiều.

## Bài 6.3 – MLE Poisson

Cho mẫu đếm `x₁..xₙ ~ Poisson(λ)`:

```text
ℓ(λ) = Σ (xᵢ log λ - λ - log xᵢ!)
λ̂ = (1/n) Σ xᵢ
I(λ) = n/λ ,  SE(λ̂) = √(λ̂/n)
CI Wald = [max(0, λ̂ - z·SE), λ̂ + z·SE],  z = Φ⁻¹(1-(1-c)/2)
```

| API | Vào | Ra |
|---|---|---|
| `poisson_mle(x)` | đếm 1D, `n≥2` | `λ̂` |
| `poisson_fisher_information(lam, n)` | `λ>0`, `n≥1` | `I(λ)` |
| `poisson_wald_ci(x, confidence)` | đếm 1D, `c∈(0,1)` | `(lower, upper)` |

Ràng buộc: **cấm** `np.var/cov/polyfit`, `np.linalg.lstsq`, `t.interval`, `norm.fit`;
**được phép** `scipy.stats.norm.ppf`. Ném `ValueError` khi đếm âm/không nguyên,
`n<2`, NaN/inf, `λ̂=0` (CI không xác định), `λ≤0`, `n<1`, confidence ngoài `(0,1)`.
Cận dưới CI kẹp về 0. Độ phức tạp `O(n)`.

Oracle: tính tay `x=[0,1,2,3,4]` → `λ̂=2`, `I(2,5)=2.5`; `λ̂=np.mean`;
CI theo công thức với `z=1.95996`; seed cố định.

## Bài 6.4 – MAP Bernoulli với tiên nghiệm Beta

Cho `y₁..yₙ ∈ {0,1}`, `yᵢ ~ Bernoulli(p)`, tiên nghiệm `p ~ Beta(α, β)`:

```text
s = Σ yᵢ,  α' = α + s,  β' = β + n - s
p | y ~ Beta(α', β')
Trung bình hậu nghiệm = α'/(α'+β')
MAP = (α'-1)/(α'+β'-2)  nếu α'>1 và β'>1
      0 / 1             nếu một phía ≤ 1
      0.5               nếu cả hai ≤ 1 (mode không xác định)
Credible interval = [Beta.ppf((1-c)/2; α',β'), Beta.ppf((1+c)/2; α',β')]
```

| API | Vào | Ra |
|---|---|---|
| `bernoulli_map(y, alpha, beta)` | nhãn 0/1, `α,β>0` | dict: `n, successes, alpha_post, beta_post, posterior_mean, map` |
| `bernoulli_credible_interval(y, alpha, beta, confidence)` | như trên + `c∈(0,1)` | `(lower, upper)` |

Ràng buộc: **cấm** `np.var/cov`, `t.interval`, `norm.fit`; **được phép**
`scipy.stats.beta.ppf`. Ném `ValueError` khi nhãn không nhị phân, mảng rỗng/2D,
NaN/inf, `α,β≤0`, confidence ngoài `(0,1)`. Độ phức tạp `O(n)`.

Oracle: tính tay `y=[1,1,0], α=β=1` → `α'=3, β'=2`, mean `0.6`, MAP `2/3`;
credible interval so `scipy.stats.beta.interval`; mode biên 0/1.

## Dung sai kiểm thử

- So sánh số: `atol=1e-8`, `rtol=1e-6`; credible interval và CI so trực tiếp qua `pytest.approx`.
- Mọi dữ liệu ngẫu nhiên dùng `np.random.default_rng(seed)`.
- Hàm thư viện chỉ dùng trong `test_ch6.py` làm oracle, không trong source.

