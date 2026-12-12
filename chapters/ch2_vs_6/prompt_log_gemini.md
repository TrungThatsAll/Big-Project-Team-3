# NHẬT KÝ SỬ DỤNG AI (AI PROMPTING LOG)

* **Dự án:** Bài tập lớn – Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding
* **Công cụ AI sử dụng:** Gemini (Phiên bản Web / Pro) & GitHub Copilot
* **Quy ước mã định danh:** `[Phần/Chương - Số thứ tự]` (Ví dụ: `[Pilot-01]`, `[Ch2-01]`, `[Ch6-02]`)

---

## Phần A: Thử nghiệm quy trình (Pilot)

### [Pilot-01] Cài đặt phép nhân hai ma trận thuần vòng lặp NumPy
* **Mục tiêu:** Sinh hàm `matrix_multiply(A, B)` không sử dụng toán tử `@`, `np.dot`, hay `np.matmul`.
* **Prompt:**
  > Vai trò: Trợ giảng lập trình toán cho ML.
  > Bối cảnh: Tôi đang cài đặt phép nhân hai ma trận từ đầu bằng Python 3.10+ và NumPy, tuân thủ `RULES.md`. Tuyệt đối không dùng `@`, `np.dot`, `np.matmul`.
  > Đặc tả bài toán:
  > - Đầu vào: $A \in \mathbb{R}^{m \times p}$, $B \in \mathbb{R}^{p \times n}$ (kiểu `np.ndarray`).
  > - Đầu ra: $C \in \mathbb{R}^{m \times n}$ với $C_{ij} = \sum_{k=1}^{p} A_{ik} B_{kj}$.
  > - Ngoại lệ: Raise `ValueError` nếu số cột của $A$ khác số hàng của $B$.
  > Yêu cầu: Trình bày thuật toán trước khi viết code, có type hints, docstring và đề xuất 5 test case.
* **Kết quả AI (Tóm tắt):**
  AI sinh hàm sử dụng 3 vòng lặp lồng nhau `for i in range(m): for j in range(n): for k in range(p):` và kiểm tra `if A.shape[1] != B.shape[0]: raise ValueError(...)`.
* **Kiểm chứng (Quality Gate 2 & 3):**
  * Đối chiếu ma trận ngẫu nhiên $3 \times 4$ và $4 \times 2$ với `A @ B`: sai số tuyệt đối $< 10^{-15}$.
  * Kiểm tra trường hợp biên với mảng 1 chiều `np.array([1, 2])`: **FAIL** (chương trình văng lỗi `IndexError: tuple index out of range` tại dòng kiểm tra `A.shape[1]` thay vì `ValueError` như đặc tả).
* **Nguyên nhân:** AI mặc định đầu vào luôn là mảng 2 chiều (2D), bỏ qua bước kiểm tra thuộc tính `ndim`.
* **Prompt sửa lỗi:**
  > Hàm `matrix_multiply` gặp lỗi `IndexError: tuple index out of range` khi truyền vào đầu vào tối thiểu `A = np.array([1, 2])`, `B = np.array([1, 2])`. Kỳ vọng: hàm phải kiểm tra số chiều và ném ra `ValueError` nếu mảng đầu vào không phải ma trận 2 chiều (`ndim != 2`). Hãy giải thích nguyên nhân và đề xuất bản sửa tối thiểu.
* **Kết quả cuối:** Đã bổ sung `if A.ndim != 2 or B.ndim != 2: raise ValueError(...)` ở đầu hàm. Toàn bộ unit test PASS 100%.
* **Bài học rút ra:** Cập nhật thêm quy tắc bắt buộc kiểm tra `ndim` và `shape` ở đầu mọi hàm vào tệp `RULES.md`.

---

## Phần B: Chương 2 – Không gian vector, Ánh xạ tuyến tính

### [Ch2-01] Trực chuẩn hóa Gram–Schmidt cổ điển (Classical Gram–Schmidt)
* **Mục tiêu:** Cài đặt hàm `gram_schmidt(V)` trực chuẩn hóa một hệ vector độc lập tuyến tính trong $\mathbb{R}^n$ mà không dùng `np.linalg.qr`.
* **Prompt:**
  > Vai trò: Trợ giảng lập trình toán cho ML.
  > Bối cảnh: Cài đặt thuật toán trực giao hóa Gram–Schmidt từ đầu bằng Python/NumPy, không dùng `np.linalg.qr` hay `scipy.linalg.orth`.
  > Bài toán: Cho ma trận $V \in \mathbb{R}^{n \times k}$ gồm $k$ vector cột độc lập tuyến tính $\mathbf{v}_1, \dots, \mathbf{v}_k$. Tìm ma trận trực chuẩn $Q \in \mathbb{R}^{n \times k}$ sao cho $Q^T Q = I_k$.
  > Yêu cầu: Trình bày công thức hình chiếu trực giao trước khi code; báo `ValueError` nếu hệ vector phụ thuộc tuyến tính; kèm type hint và docstring.
* **Kết quả AI (Tóm tắt):**
  AI viết vòng lặp tính $\mathbf{u}_j = \mathbf{v}_j - \sum_{i=1}^{j-1} \frac{\langle \mathbf{v}_j, \mathbf{q}_i \rangle}{\langle \mathbf{q}_i, \mathbf{q}_i \rangle} \mathbf{q}_i$ và chuẩn hóa $\mathbf{q}_j = \frac{\mathbf{u}_j}{\|\mathbf{u}_j\|_2}$.
* **Kiểm chứng:**
  * Với hệ cơ sở $\{(1, 1, 1)^T, (1, 1, 0)^T, (0, 1, 1)^T\}$: khớp hoàn toàn với kết quả tính tay và `np.linalg.qr` (sai số $< 10^{-14}$).
  * Kiểm thử tính chất trên ma trận Hilbert $6 \times 6$ (số điều kiện lớn, gần suy biến): **SAI / KÉM ỔN ĐỊNH** ($\|Q^T Q - I\|_F \approx 4.2 \times 10^{-3}$, mất tính trực giao nghiêm trọng).
* **Nguyên nhân:** Thuật toán Gram–Schmidt cổ điển (CGS) tích lũy sai số làm tròn dấu phẩy động khi các vector gần song song. Cần chuyển sang Gram–Schmidt cải tiến (Modified Gram–Schmidt - MGS).
* **Prompt sửa lỗi:**
  > Khi chạy kiểm chứng trên ma trận Hilbert $6 \times 6$, hàm `gram_schmidt` bị mất tính trực giao với sai số $\|Q^T Q - I\|_F = 4.2 \times 10^{-3}$ (vượt ngưỡng $10^{-8}$). Nguyên nhân do thuật toán Gram–Schmidt cổ điển không ổn định số học. Hãy giải thích sự khác biệt về mặt tính toán giữa Classical Gram–Schmidt và Modified Gram–Schmidt (MGS), sau đó tái cấu trúc hàm sang MGS.
* **Kết quả cuối:** Chuyển sang MGS (cập nhật trực tiếp phần dư $\mathbf{u}_j$ sau mỗi phép chiếu lên $\mathbf{q}_i$). Sai số trực giao giảm xuống $1.1 \times 10^{-10}$, đạt chuẩn Quality Gate 3.
* **Bài học rút ra:** Với các thuật toán đại số tuyến tính số, luôn phải kiểm thử trên ma trận có số điều kiện lớn (như ma trận Hilbert) chứ không chỉ thử trên số nguyên nhỏ.

### [Ch2-02] Cài đặt thuật toán PCA từ đầu và Ma trận chuyển cơ sở
* **Mục tiêu:** Xây dựng lớp/hàm thực hiện PCA (Principal Component Analysis) bằng cách tự lập ma trận hiệp phương sai và chéo hóa trực giao bằng `np.linalg.eigh`.
* **Prompt:**
  > Vai trò: Trợ giảng lập trình toán cho ML.
  > Bối cảnh: Cài đặt PCA từ đầu cho tập dữ liệu $X \in \mathbb{R}^{N \times d}$ mà không dùng `scikit-learn`.
  > Bài toán:
  > 1. Quy tâm dữ liệu: $\tilde{X} = X - \boldsymbol{\mu}^T$.
  > 2. Tính ma trận hiệp phương sai mẫu không chệch $\Sigma = \frac{1}{N-1} \tilde{X}^T \tilde{X}$.
  > 3. Dùng `np.linalg.eigh` để tìm trị riêng, vector riêng; sắp xếp giảm dần theo trị riêng và chọn $k$ thành phần chính $W_k \in \mathbb{R}^{d \times k}$.
  > 4. Trả về dữ liệu chiếu $Z = \tilde{X} W_k$ và dữ liệu tái tạo $\hat{X} = Z W_k^T + \boldsymbol{\mu}^T$.
  > Yêu cầu: Giải thích vì sao dùng `eigh` thay vì `eig`, viết code sạch có docstring và unit test đối chiếu với `sklearn.decomposition.PCA`.
* **Kết quả AI (Tóm tắt):**
  AI giải thích đúng tính chất đối xứng thực của ma trận hiệp phương sai $\Sigma$, dùng `idx = np.argsort(eigenvalues)[::-1]` để đảo ngược thứ tự tăng dần mặc định của `np.linalg.eigh`, tính toán chính xác phép chiếu và tái tạo.
* **Kiểm chứng:**
  * Chạy trên $N = 300$ mẫu dữ liệu $\mathbb{R}^3$, giảm xuống $k = 2$ chiều.
  * Đối chiếu phương sai giải thích được (explained variance) và sai số tái tạo trung bình (MSE) với `sklearn.decomposition.PCA(n_components=2)`: trùng khớp đến 12 chữ số thập phân (sai số $< 10^{-12}$).
* **Kết quả cuối:** Đạt 100% tiêu chí ngay lần sinh mã đầu tiên.
* **Bài học rút ra:** Việc chỉ định rõ hàm phân rã (`np.linalg.eigh`) và yêu cầu sắp xếp thứ tự trị riêng ngay trong đặc tả giúp tránh được lỗi phổ biến là quên rằng `eigh` trả về trị riêng theo thứ tự tăng dần.

---

## Phần B: Chương 6 – Các đặc trưng mẫu và Phương pháp ước lượng

### [Ch6-01] Bộ phân loại sinh Gaussian (Gaussian Generative Classifier) bằng MLE & Quy tắc Bayes
* **Mục tiêu:** Tự cài đặt ước lượng hợp lý cực đại (MLE) cho kỳ vọng $\boldsymbol{\mu}_k$, ma trận hiệp phương sai $\Sigma_k$ theo từng lớp và phân loại dựa trên định lý Bayes.
* **Prompt:**
  > Vai trò: Trợ giảng lập trình toán cho ML.
  > Bối cảnh: Cài đặt bộ phân loại sinh Gaussian (QDA/LDA) cho bài toán phân loại $K$ lớp từ đầu bằng NumPy/SciPy, không dùng `scikit-learn` trong mã nguồn chính.
  > Công thức toán học:
  > - Tiên nghiệm lớp: $\hat{\pi}_k = \frac{N_k}{N}$.
  > - Kỳ vọng MLE: $\hat{\boldsymbol{\mu}}_k = \frac{1}{N_k} \sum_{i: y_i = k} \mathbf{x}_i$.
  > - Hiệp phương sai MLE: $\hat{\Sigma}_k = \frac{1}{N_k} \sum_{i: y_i = k} (\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)(\mathbf{x}_i - \hat{\boldsymbol{\mu}}_k)^T$.
  > - Mật độ chuẩn nhiều chiều: $\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \Sigma_k) = \frac{1}{(2\pi)^{d/2} |\Sigma_k|^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_k)^T \Sigma_k^{-1} (\mathbf{x} - \boldsymbol{\mu}_k)\right)$.
  > Yêu cầu: Viết hàm `fit` và `predict_proba` tính xác suất hậu nghiệm $P(C_k \mid \mathbf{x})$.
* **Kết quả AI (Tóm tắt):**
  AI cài đặt hàm tính mật độ Gaussian trực tiếp bằng công thức hàm mũ `np.exp(...)` rồi chia tổng xác suất $\sum_j \pi_j \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_j, \Sigma_j)$.
* **Kiểm chứng:**
  * Với dữ liệu 2 chiều, khoảng cách gần tâm cụm: kết quả khớp với `GaussianNB` / `QuadraticDiscriminantAnalysis` của `scikit-learn`.
  * Thử nghiệm với điểm ngoại lai (outlier) nằm xa tâm cụm (khoảng cách Mahalanobis lớn) hoặc số chiều $d = 50$: **FAIL** (xảy ra lỗi `RuntimeWarning: invalid value encountered in divide`, kết quả `predict_proba` trả về `NaN`).
* **Nguyên nhân:** Khi khoảng cách lớn, giá trị trong hàm $\exp(-\frac{1}{2} \dots)$ quá âm gây tràn số dưới (underflow) về `0.0` ở cả tử số và mẫu số, dẫn đến phép chia `0.0 / 0.0 = NaN`.
* **Prompt sửa lỗi:**
  > Hàm `predict_proba` trả về `NaN` khi điểm dữ liệu kiểm thử nằm xa tâm cụm (ví dụ $\mathbf{x} = [100, 100]^T$) do tràn số dưới (underflow) ở hàm `np.exp`. Hãy hướng dẫn cách chuyển toàn bộ tính toán sang không gian logarit (log-likelihood) và áp dụng kỹ thuật **Log-Sum-Exp** để chuẩn hóa xác suất hậu nghiệm ổn định về mặt số học.
* **Kết quả cuối:** AI chuyển sang tính $\log \pi_k + \log \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \Sigma_k)$ sử dụng `np.linalg.slogdet` và trừ đi giá trị $\max_k (\text{log\_prob}_k)$ trước khi lấy lũy thừa. Hàm chạy ổn định với mọi dữ liệu ngoại lai, sai số so với `scipy.special.logsumexp` $< 10^{-14}$.
* **Bài học rút ra:** Trong xác suất và Machine Learning, không bao giờ tính tích hoặc hàm mũ của các xác suất trực tiếp; luôn phải làm việc trên không gian logarit và dùng thủ thuật Log-Sum-Exp.

### [Ch6-02] Hồi quy Ridge dưới góc nhìn Ước lượng hậu nghiệm cực đại (MAP) & Khoảng tin cậy
* **Mục tiêu:** Cài đặt nghiệm dạng đóng của hồi quy tuyến tính theo ước lượng MAP với tiên nghiệm chuẩn $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 I)$ và hàm tính khoảng tin cậy $95\%$ cho trung bình mẫu bằng phân phối Student.
* **Prompt:**
  > Vai trò: Trợ giảng lập trình toán cho ML.
  > Bối cảnh: Cài đặt hàm `fit_ridge_map(X, y, alpha)` tìm vector trọng số $\mathbf{w}_{\text{MAP}}$ cho mô hình hồi quy tuyến tính có hệ số chặn (bias), và hàm `confidence_interval_mean(data, confidence=0.95)`.
  > Bài toán:
  > - Nghiệm MAP: $\hat{\mathbf{w}}_{\text{MAP}} = (X^T X + \alpha I)^{-1} X^T \mathbf{y}$ với $\alpha = \frac{\sigma^2}{\tau^2}$. Lưu ý: không phạt (regularize) hệ số chặn $w_0$.
  > - Khoảng tin cậy: $\bar{X} \pm t_{1 - \alpha/2, n-1} \frac{S'}{\sqrt{n}}$ với $S'$ là độ lệch chuẩn mẫu hiệu chỉnh (`ddof=1`).
  > Yêu cầu: Tự cài đặt hàm giải hệ phương trình tuyến tính thay vì dùng `np.linalg.inv`, đối chiếu kết quả với `sklearn.linear_model.Ridge` và `scipy.stats.t.interval`.
* **Kết quả AI (Tóm tắt):**
  AI tự động thêm cột `1` vào đầu ma trận $X$, tạo ma trận đơn vị $I$ và gán `I[0, 0] = 0` để không chính quy hóa hệ số chặn $w_0$, sau đó gọi hàm giải hệ Gauss–Jordan từ Chương 1 để tìm $\hat{\mathbf{w}}_{\text{MAP}}$. Với khoảng tin cậy, AI dùng `scipy.stats.t.ppf` để tra phân vị Student.
* **Kiểm chứng:**
  * Đối chiếu trọng số $\hat{\mathbf{w}}_{\text{MAP}}$ và hệ số chặn $w_0$ với `sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=True)`: sai số tuyệt đối $< 10^{-11}$.
  * Chạy mô phỏng Monte Carlo $M = 1000$ lần với mẫu $n = 40$ từ $\mathcal{N}(10, 9)$: tỷ lệ độ phủ thực nghiệm đạt $94.9\% \approx 95.0\%$, khớp hoàn toàn với lý thuyết và `scipy.stats.t.interval`.
* **Kết quả cuối:** Đạt chuẩn toàn bộ các tiêu chí trong `checklist.md`.
* **Bài học rút ra:** Việc nhấn mạnh chi tiết *"không phạt hệ số chặn $w_0$"* trong prompt giúp kết quả tự cài khớp chính xác 100% với hành vi mặc định của thư viện `scikit-learn`.