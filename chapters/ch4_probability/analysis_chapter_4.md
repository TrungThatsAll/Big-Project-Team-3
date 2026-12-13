# Phân Tích & Đánh Giá – Chương 4: Tổ Hợp và Xác Suất

## 1. Bản chất toán học và kỹ thuật số học đã áp dụng

* **Tổ hợp & PMF trong miền log (`mathml.py` – Bài 1):** Thay vì tính trực tiếp $n!$ dễ gây tràn số (`OverflowError`), hàm `log_comb` dùng `math.lgamma` theo công thức $\ln C(n, k) = \ln\Gamma(n+1) - \ln\Gamma(k+1) - \ln\Gamma(n-k+1)$, còn `safe_comb` / `safe_perm` nhân–chia nguyên tuần tự. `binomial_pmf` và `hypergeom_pmf` tính tổng trong miền log rồi mới lấy $\exp$, đồng thời rẽ nhánh riêng cho biên $p = 0, p = 1$ để tránh $\ln(0)$.
* **Sinh mẫu biến đổi ngược & Phương sai hai lượt (Bài 2):** Dùng nguồn $U \sim U(0, 1)$ từ `np.random.default_rng(seed)` để sinh mẫu phân phối Đều và Mũ ($X = -\frac{1}{\lambda}\ln(1 - U)$, dùng $1 - U \in (0, 1]$ để tránh $\ln(0)$). Hàm `discrete_1d_stats` và `discrete_2d_analysis` áp dụng công thức phương sai hai lượt $D[X] = \sum (x_i - E[X])^2 p_i$ nhằm chống triệt tiêu chữ số có nghĩa khi dữ liệu có độ lớn $10^9$.
* **Chuẩn nhiều chiều (Cholesky + Box–Muller) & Naive Bayes (Bài 3):**
  * Tự cài phân rã Cholesky $\Lambda = L L^T$ (kiểm tra đối xứng $|A - A^T| \le \text{tol}$ và xác định dương tại từng trục) kết hợp biến đổi Box–Muller để sinh $Z \sim \mathcal{N}(0, I_d)$, sau đó biến đổi affine $X = \mu + L Z$.
  * `CategoricalNaiveBayes` dùng làm trơn Laplace $\alpha > 0$ cho $P(x_j = v \mid y = c) = \frac{N_{c,j,v} + \alpha}{N_c + \alpha K_j}$ để tránh xác suất $0$, và chuẩn hóa log-hậu nghiệm bằng kỹ thuật `log-sum-exp` (trừ đi giá trị lớn nhất theo từng hàng) để tránh tràn/hụt số mũ.

---

## 2. Kết quả thực nghiệm và đối chiếu Oracle

Toàn bộ **31/31 unit test** qua 4 file (`test_mathml.py`, `test_bai1.py`, `test_bai2.py`, `test_bai3.py`) đều **PASSED 100%** với `seed = 42`.

| Bài toán / Hàm | Kết quả tự cài (`mathml.py`) | Oracle độc lập | Mức sai số thực tế |
| :--- | :--- | :--- | :--- |
| Tổ hợp & Nhị thức ($n=1000, k=500$) | $C(10,3)=120$, $P(X=500)=0.02522502$ | `math.comb`, `scipy.stats.binom` | `< 1e-8` (không tràn số) |
| Bayes 3 phân xưởng | $P(B)=0.031$, hậu nghiệm $[0.1935, 0.4839, 0.3226]$ | Tính tay ($[6, 15, 10]/31$) | `< 1e-8` (MC $N=10^6$: $3.80 \times 10^{-5}$) |
| 5 Phân phối (Chuẩn tắc tại $x=0$) | $f(0)=0.39894228$, $F(0)=0.50000000$ | `scipy.stats.{binom, poisson, norm, uniform, expon}` | `atol=1e-8`, `rtol=1e-6` |
| Danh mục 2D & Ổn định $10^9$ | $s^*=0.5$, $\text{Var}_{\min}=0.8$; $\text{Var}(10^9+\{1,2,3\})=2/3$ | Tính tay & Grid search $10\,000$ điểm | `< 1e-8` (grid: `< 1e-6`) |
| Chuẩn nhiều chiều ($N=100\,000$) | $\hat{\mu}=[1.0016, -2.0002]$, $\hat{\Lambda}=[[1.9915, 0.8005], [0.8005, 1.0065]]$ | Lý thuyết & `np.mean`/`np.cov` | $\|\Delta\mu\|_\infty=1.62\times 10^{-3}$, $\|\Delta\Lambda\|_\infty=8.47\times 10^{-3}$ (`atol=1e-10` vs NumPy) |
| Categorical Naive Bayes ($\alpha=1.0$) | 4 mẫu: $[0.75, 0.25]$; Thời tiết 14 mẫu: acc $92.86\%$ | Tính tay & `sklearn.CategoricalNB` | `atol=1e-8` |

* **Nhận xét hội tụ & rủi ro đầu tư:**
  * **Monte Carlo (4 máy sản xuất):** Sai số $|\hat{P}(B) - P(B)|$ giảm từ $9.50 \times 10^{-3}$ ($N=10^3$) xuống $3.60 \times 10^{-5}$ ($N=10^6$), và $\max|\text{err post}|$ giảm từ $6.78 \times 10^{-2}$ xuống $3.70 \times 10^{-3}$, đúng quy luật $O(1/\sqrt{N})$.
  * **LLN & CLT ($\text{Exp}(\lambda=2.0)$):** Với $N=10\,000$, $\bar{x}=0.49693 \approx 0.5$ và $s^2=0.25405 \approx 0.25$. Với CLT ($n=50, 5\,000$ lần lặp), $\text{mean}(\bar{X})=0.49977$, $\text{var}(\bar{X})=0.005102 \approx \sigma^2/n = 0.005$, tỷ lệ $P(|Z|\le 1.96)=0.9492$ khớp sát chuẩn tắc.
  * **So sánh rủi ro đầu tư:** Ở Bài 2, Dự án A ($E=10, D=10$) có cùng kỳ vọng nhưng phương sai nhỏ hơn $4$ lần Dự án B ($E=10, D=40$) nên ít rủi ro hơn. Trong danh mục 2D, phân bổ $s^* = 0.5$ giúp giảm phương sai xuống $\text{Var}_{\min} = 0.8 < \min(D[X], D[Y]) = 1.0$.

---

## 3. Trả lời 3 câu hỏi phản biện của Chương 4

1. **AI có nhầm $P(A \mid B)$ với $P(B \mid A)$ không?**
   * **Phân biệt:** $P(A_i)$ là xác suất tiên nghiệm (`priors`), $P(B \mid A_i)$ là khả năng (`likelihoods`), còn $P(A_i \mid B) = \frac{P(A_i)P(B \mid A_i)}{P(B)}$ là xác suất hậu nghiệm (`posteriors`).
   * **Thực tế phiên chat:** AI **không mắc lỗi này**. Trong `bayes_theorem` và `monte_carlo_bayes`, nhánh $A_i$ được sinh trước theo `priors`, sau đó mới kiểm tra biến cố $B$ theo `likelihoods[classes]`. Kết quả 3 phân xưởng ra chính xác $[6/31, 15/31, 10/31]$ và 4 máy sản xuất ra $[20, 60, 140, 75]/295$.

2. **Hiệp phương sai $\text{Cov}(X, Y) = 0$ có suy ra hai biến độc lập không?**
   * **Khẳng định:** **Không.** $\text{Cov}(X, Y) = 0$ chỉ thể hiện không có tương quan *tuyến tính*, không loại trừ phụ thuộc phi tuyến.
   * **Ví dụ ngược đã chạy trong `main_bai2.py`:** Chọn $X \in \{-1, 0, 1\}$ với xác suất đều $1/3$ và $Y = X^2 \in \{0, 1\}$. Hàm `discrete_2d_analysis` cho $\text{Cov}(X, Y) = 0.0$, nhưng $P(X=0, Y=1) = 0 \ne P(X=0)P(Y=1) = \frac{1}{3} \cdot \frac{2}{3} = \frac{2}{9}$, chứng minh $X$ và $Y$ không độc lập.

3. **Cận Chebyshev chặt đến mức nào so với xác suất thực?**
   * **So sánh thực nghiệm từ `main_bai2.py` ($\text{Exp}(\lambda=2.0), N=10\,000$):**

     | $k$ | Xác suất thực nghiệm $P(\|X-\mu\| \ge k\sigma)$ | Cận Chebyshev $1/k^2$ |
     | :-: | :-: | :-: |
     | $1.5$ | `0.0811` | `0.4444` |
     | $2.0$ | `0.0497` | `0.2500` |
     | $3.0$ | `0.0187` | `0.1111` |
     | $4.0$ | `0.0073` | `0.0625` |

   * **Giải thích:** Cận Chebyshev **khá lỏng** (lớn hơn xác suất thực khoảng $5$–$8$ lần) vì nó đúng cho *mọi* phân phối có phương sai hữu hạn mà không sử dụng hình dạng cụ thể của phân phối (như đuôi giảm theo hàm mũ của $\text{Exp}(\lambda)$).

---

## 4. Đánh giá quá trình Vibe Coding ở Chương 4

* **Những điểm AI làm tốt ngay lần đầu:**
  * Chuyển hóa chính xác toàn bộ công thức từ `spec.md` sang `mathml.py` (tổ hợp miền log, Cholesky tự cài, Box–Muller, `log-sum-exp`), pass 12/12 `test_mathml.py` ngay lượt đầu mà không vi phạm danh mục hàm cấm.
  * Giữ đúng tính bất biến dữ liệu (`copy=True`), Type Hints và Docstring chuẩn NumPy xuyên suốt cả 3 bài.
* **Các lỗi thực tế đã phát hiện và sửa chữa qua kiểm thử:**
  * Ở `main_bai1.py`, phát hiện lỗi ký tự xuống dòng trong chuỗi `print` và đã sửa ngay trước khi chốt bản cuối.
  * Ở `main_bai2.py`, bài test quét tự động hàm cấm (`test_no_banned_apis_in_main_bai2`) phát hiện chuỗi `np.mean/np.var` xuất hiện trong docstring của hàm phụ `_sample_mean_and_var`; đã làm sạch docstring để đạt 0/0 vi phạm.
* **Các trường hợp biên đã được khóa chặt bằng `pytest`:** `tol = 1e-12` thay vì so sánh `== 0`, chặn mảng rỗng/`NaN`/`inf`/số phức, biên $p \in \{0, 1\}$, biến hằng khi tính tương quan, ma trận `cov` không đối xứng hoặc không xác định dương, gọi `predict` trước `fit`, và đặc trưng có tần suất $0$ ở lớp `No` (`Outlook=1` trong tập thời tiết 14 mẫu) vẫn tính đúng nhờ làm trơn Laplace.