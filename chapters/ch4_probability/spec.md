# SPEC – Chương 4: Tổ hợp và Xác suất

> Bước 1 của Flow: đặc tả bài toán trước khi sinh mã. Bước 2: chốt Oracle độc lập.

## 1. Mục tiêu và phạm vi
Tự cài đặt các hàm đếm an toàn số học, công thức xác suất đầy đủ/Bayes kèm mô phỏng Monte Carlo; các phân phối xác suất cơ bản, bộ sinh mẫu biến đổi ngược, bất đẳng thức xác suất, đặc trưng đại lượng/vector ngẫu nhiên 1D–2D; và ứng dụng Machine Learning gồm sinh mẫu chuẩn nhiều chiều (tái sử dụng Cholesky Chương 2) cùng bộ phân loại Categorical Naive Bayes có làm trơn Laplace.

## 2. Quy ước chung
- Python 3.10+, NumPy chỉ dùng làm kiểu mảng, cấp phát mảng và phép toán phần tử cơ bản; `math.lgamma`, `math.erf` được dùng cho tính toán ổn định số học.
- Mọi dữ liệu số thực chuyển sang `np.float64`; các hàm tuyệt đối không sửa dữ liệu đầu vào (`copy=True`).
- Dung sai mặc định: `tol = 1e-12` khi kiểm tra tổng xác suất bằng $1$, kiểm tra phương sai bằng $0$ hoặc xác suất biên bằng $0$.
- Sai số kiểm thử: `atol = 1e-8`, `rtol = 1e-6` cho các hàm giải tích; sai số mô phỏng Monte Carlo giảm theo $O(1/\sqrt{N})$ với hạt giống cố định `np.random.default_rng(seed)`.
- Không dùng trong `src/`, `mlmath/`: `math.comb`, `math.perm`, `math.factorial`, `np.mean`, `np.var`, `np.std`, `np.cov`, `np.corrcoef`, `scipy.stats.*`, `rng.exponential`, `rng.normal`, `rng.multivariate_normal`, `sklearn.naive_bayes.*`. Các hàm này **chỉ** dùng trong `tests/` làm Oracle đối chiếu.

## 3. Đặc tả hàm

| Hàm | Đầu vào / shape | Đầu ra / shape | Công thức / quy tắc |
|---|---|---|---|
| `log_comb(n, k)` | `n, k`: int $\ge 0$ | `float` | $\ln\Gamma(n+1) - \ln\Gamma(k+1) - \ln\Gamma(n-k+1)$ |
| `safe_comb(n, k)` / `safe_perm(n, k)` | `n, k`: int $\ge 0$ | `int` | Tính truy hồi an toàn tránh tràn số |
| `binomial_pmf(n, k, p)` | `n, k`: int; `p` $\in [0,1]$ | `float` | $\exp(\ln C(n,k) + k\ln p + (n-k)\ln(1-p))$ |
| `hypergeom_pmf(N, K, n, k)` | `N, K, n, k`: int | `float` | $\exp(\ln C(K,k) + \ln C(N-K, n-k) - \ln C(N,n))$ |
| `bayes_theorem(priors, likelihoods)` | `(m,)`, `(m,)` | `(float, (m,))` | $P(B)=\sum P(A_i)P(B\mid A_i)$; $P(A_i\mid B)=P(A_i)P(B\mid A_i)/P(B)$ |
| `monte_carlo_bayes(priors, likelihoods, n_samples, seed)` | `(m,)`, `(m,)`, int, int | `(float, (m,))` | Mô phỏng tần suất bằng `default_rng(seed)` |
| `poisson_pmf(k, lam)` | `k`: int/(shape); `lam` $>0$ | `float` / cùng shape | $\exp(k\ln\lambda - \lambda - \ln\Gamma(k+1))$ |
| `normal_pdf(x, mu, sigma)` / `normal_cdf(x, mu, sigma)` | `x`: float/(shape); `sigma` $>0$ | cùng shape `x` | $f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$; $F(x)=\frac{1}{2}[1+\text{erf}(\frac{x-\mu}{\sigma\sqrt{2}})]$ |
| `uniform_pdf/cdf(x, a, b)` & `exponential_pdf/cdf(x, lam)` | `x`: float/(shape); $a<b$, $\lambda>0$ | cùng shape `x` | Đúng định nghĩa từng nhánh trên miền xác định |
| `sample_uniform_inv(a, b, size, seed)` | `a<b`, `size>0`, `seed` | `(size,)` | $X = a + (b-a)U$ với $U \sim U(0,1)$ |
| `sample_exponential_inv(lam, size, seed)` | `lam>0`, `size>0`, `seed` | `(size,)` | $X = -\frac{1}{\lambda}\ln(1-U)$ với $U \in [0, 1)$ |
| `markov_bound(mean, a)` / `chebyshev_bound(var, eps)` | `float > 0` | `float` | $P(X \ge a) \le E[X]/a$; $P(\|X-\mu\| \ge \epsilon) \le D[X]/\epsilon^2$ |
| `discrete_1d_stats(values, probs)` | `(m,)`, `(m,)` | `dict` | $E[X], D[X]$ (công thức 2 lượt), $\text{std}, \text{Mod}, \text{Med}$ |
| `discrete_2d_analysis(x, y, joint)` | `(m,)`, `(k,)`, `(m,k)` | `dict` | Phân phối biên $p_X, p_Y$, $\text{Cov}(X,Y)$, $\rho(X,Y)$, $E[Y\mid X=x]$ |
| `min_variance_portfolio(x, y, joint)` | `(m,)`, `(k,)`, `(m,k)` | `(float, float, float)` | $s^* = \text{clip}\left(\frac{D[Y]-\text{Cov}(X,Y)}{D[X]+D[Y]-2\text{Cov}(X,Y)}, 0, 1\right)$ |
| `sample_mvn(mu, cov, n_samples, seed)` | `(d,)`, `(d,d)`, int, int | `(n_samples, d)` | Box–Muller + $X = \mu + LZ$ với $\Lambda = LL^T$ (`mlmath.ch2.cholesky`) |
| `estimate_mvn_params(X)` | `(N, d)` với $N \ge 2$ | `((d,), (d,d))` | $\hat{\mu} = \frac{1}{N}\sum x_i$; $\hat{\Lambda} = \frac{1}{N-1}\sum (x_i-\hat{\mu})(x_i-\hat{\mu})^T$ |
| `CategoricalNaiveBayes(alpha)` | `X`: `(N,d)`, `y`: `(N,)` | `proba (M,C)`, `pred (M,)` | Làm trơn Laplace $\alpha > 0$, tính log-hậu nghiệm + `log-sum-exp` |

## 4. Oracle được chốt trước khi code

### Bài 1 – Tổ hợp an toàn số học, Xác suất đầy đủ, Bayes & Monte Carlo
- Tổ hợp & Nhị thức: $C(10, 3) = 120$, $P(10, 3) = 720$; với $n=4, k=2, p=0.5 \implies P(X=2) = 6 \cdot 0.5^4 = 0.375$.
- Bài mẫu 3 phân xưởng: `priors = [0.3, 0.5, 0.2]`, `likelihoods = [0.02, 0.03, 0.05]`.
  - $P(B) = 0.3(0.02) + 0.5(0.03) + 0.2(0.05) = 0.031$.
  - $P(A_i \mid B) = [6/31,\; 15/31,\; 10/31] \approx [0.19354839,\; 0.48387097,\; 0.32258065]$.
  - Phân xưởng 2 có khả năng cao nhất.
- Đối chiếu độc lập trong `tests/` với `scipy.stats.binom.pmf`, `scipy.stats.hypergeom.pmf` và `math.comb`; mô phỏng Monte Carlo tại $N = 10^6$ có sai số $< 10^{-3}$.

### Bài 2 – Phân phối, Sinh mẫu, Bất đẳng thức & Vector ngẫu nhiên 1D–2D
- Phân phối chuẩn tắc $\mathcal{N}(0,1)$: $f(0) = 1/\sqrt{2\pi} \approx 0.39894228$, $F(0) = 0.5$; đối chiếu toàn bộ 5 phân phối với `scipy.stats.{binom, poisson, norm, uniform, expon}`.
- Vector ngẫu nhiên 2D: $X \in \{0, 2\}$, $Y \in \{0, 2\}$, bảng đồng thời `joint = [[0.4, 0.1], [0.1, 0.4]]`.
  - Biên $p_X = p_Y = [0.5, 0.5] \implies E[X]=E[Y]=1.0$, $D[X]=D[Y]=1.0$.
  - $\text{Cov}(X,Y) = 0.4(1) + 0.1(-1) + 0.1(-1) + 0.4(1) = 0.6 \implies \rho(X,Y) = 0.6$.
  - Kỳ vọng có điều kiện: $E[Y \mid X=0] = 0.4$, $E[Y \mid X=2] = 1.6$. Kiểm chứng Luật kỳ vọng toàn phần: $E[E[Y\mid X]] = 0.5(0.4) + 0.5(1.6) = 1.0 = E[Y]$.
  - Danh mục tối thiểu hóa rủi ro: $s^* = (1.0 - 0.6)/(1.0 + 1.0 - 1.2) = 0.5$, $\text{Var}(W(0.5)) = 0.8$.

### Bài 3 – Ứng dụng ML: Chuẩn nhiều chiều (Cholesky) & Categorical Naive Bayes
- Chuẩn nhiều chiều: $\mu = [1.0, -2.0]$, $\Lambda = [[2.0, 0.8], [0.8, 1.0]]$ (đối xứng xác định dương). Sinh $N = 100\,000$ mẫu (`seed=42`), kiểm tra $\|\hat{\mu} - \mu\|_\infty < 2\times 10^{-2}$, $\|\hat{\Lambda} - \Lambda\|_\infty < 5\times 10^{-2}$; đối chiếu `estimate_mvn_params` với `np.mean` và `np.cov(..., rowvar=False)` đạt `atol=1e-10`.
- Categorical Naive Bayes ($\alpha = 1.0$): $X_{\text{train}} = [[0,0],[0,1],[1,0],[1,1]]$, $y_{\text{train}} = [0,0,1,1]$ ($K_0=2, K_1=2$).
  - Với $x_{\text{test}} = [0, 0]$: tính tay ra điểm chưa chuẩn hóa lớp 0 là $0.5 \cdot (3/4) \cdot 0.5 = 3/16$, lớp 1 là $0.5 \cdot (1/4) \cdot 0.5 = 1/16 \implies P(y=0\mid x) = 0.75$, $P(y=1\mid x) = 0.25$, $\hat{y} = 0$.
  - Đối chiếu trực tiếp `predict_proba` và `predict` với `sklearn.naive_bayes.CategoricalNB(alpha=1.0)` trong `tests/` đạt `atol=1e-8`.

## 5. Trường hợp biên bắt buộc
- Tổ hợp/Nhị thức: $n$ lớn ($n=1000, k=500, p=0.5$) không tràn số `OverflowError`; $p=0$ hoặc $p=1$ không gây $\ln(0)$; $k<0$ hoặc $k>n$ ném `ValueError`.
- Bayes: `priors` có giá trị âm, tổng khác $1$ quá `tol`, lệch shape với `likelihoods`, hoặc $P(B) \le \text{tol}$ $\rightarrow$ `raise ValueError`.
- Phân phối & Bất đẳng thức: $\lambda \le 0$, $\sigma \le 0$, $a \ge b$, hoặc dữ liệu âm truyền vào `markov_bound` $\rightarrow$ `raise ValueError`.
- Vector ngẫu nhiên 1D/2D: dữ liệu giá trị lớn ($x_i \in \{10^9+1, 10^9+2, 10^9+3\}$) kiểm tra ổn định số học; biến hằng ($D[X]=0$) khi tính tương quan $\rightarrow$ `raise ValueError`.
- Chuẩn nhiều chiều & Naive Bayes: `cov` không đối xứng hoặc không xác định dương $\rightarrow$ `raise ValueError`; `n_samples <= 1` khi ước lượng $\hat{\Lambda}$ $\rightarrow$ `raise ValueError`; gọi `predict` trước `fit` hoặc $\alpha < 0$ $\rightarrow$ `raise ValueError`; đặc trưng trong `X_test` có tần suất bằng $0$ ở lớp $c$ vẫn tính đúng nhờ làm trơn Laplace.
- Kiểm tra mọi đầu vào mảng không bị `mutate`.

## 6. Điều kiện nghiệm thu
Chỉ qua **Quality Gate 1** khi `spec.md` và Oracle đã được duyệt; **Gate 2** khi người thực hiện tự giải thích được từng thuật toán, hoàn thành bản tự học `selfstudy.md` (1–2 trang kèm 3–5 câu hỏi tự đặt) và trả lời 3 câu hỏi phản biện; **Gate 3** khi toàn bộ `pytest` pass 100% và sai số nằm trong ngưỡng quy định.

## 7. Đề mẫu và đề tự đặt (dữ liệu + Oracle)

| Bài | Đầu vào | Oracle độc lập |
|---|---|---|
| Mẫu Bayes 3 phân xưởng | `priors=[0.3, 0.5, 0.2]`, `lik=[0.02, 0.03, 0.05]` | $P(B)=0.031$; hậu nghiệm $[6/31, 15/31, 10/31]$; Monte Carlo khớp khi $N \to 10^6$ |
| Mẫu Bernoulli trắc nghiệm | $n=10$ câu, $p=0.25$ | Số câu đúng khả năng nhất $k_{\text{mode}} = \lfloor (n+1)p \rfloor = 2$, $P(X=2) \approx 0.28156757$ |
| Mẫu đầu tư 1D (so sánh rủi ro) | Dự án A: $x=[5, 10, 15], p=[0.2, 0.6, 0.2]$; Dự án B: $x=[0, 10, 20], p=[0.2, 0.6, 0.2]$ | Cùng $E=10$; $D[A]=10 < D[B]=40 \implies$ dự án A ít rủi ro hơn |
| Mẫu cổ phiếu – trái phiếu 2D | $X \in \{0, 2\}, Y \in \{0, 2\}$, `joint=[[0.4, 0.1], [0.1, 0.4]]` | $\text{Cov}=0.6, \rho=0.6, s^*=0.5, \text{Var}_{\min}=0.8$; khớp grid search $10\,000$ điểm |
| Ví dụ ngược phản biện | $X \in \{-1, 0, 1\}$ đều, $Y = X^2$ | $\text{Cov}(X, Y) = 0$ nhưng $P(X=0, Y=1) = 0 \ne P(X=0)P(Y=1) = 2/9$ (không độc lập) |
| Tự đặt cơ bản (Bayes + Monte Carlo) | 4 máy sản xuất `priors=[0.2, 0.3, 0.35, 0.15]`, lỗi `[0.01, 0.02, 0.04, 0.05]` | $P(B)=0.0295$; hậu nghiệm $[20, 60, 140, 75]/295$; sai số Monte Carlo giảm theo $1/\sqrt{N}$ |
| Tự đặt ML (Categorical Naive Bayes) | Tập dữ liệu phân loại thời tiết/chơi thể thao (14 mẫu train, 4 đặc trưng rời rạc, 2 lớp) | Đối chiếu trực tiếp `predict_proba` và `predict` với `sklearn.naive_bayes.CategoricalNB(alpha=1.0)` đạt `atol=1e-8` |

Thí nghiệm mô phỏng (seed 42): vẽ histogram mẫu sinh từ `sample_exponential_inv` ($\lambda=2.0, N=10\,000$) chồng đường PDF lý thuyết; vẽ đường hội tụ Luật số lớn (LLN) và histogram trung bình mẫu $\bar{X}_n$ ($n=50$, $5\,000$ lần lặp) chồng đường chuẩn $\mathcal{N}(\mu, \sigma^2/n)$ để minh họa CLT; so sánh xác suất thực nghiệm $P(|X-\mu| \ge k\sigma)$ với cận Chebyshev $1/k^2$ tại $k \in \{1.5, 2, 3, 4\}$.