# Bài tập lớn: Vibecoding các phương pháp toán cho Máy học

* **Lớp học phần:** `[HKI2627] - [012012710204]` – Các phương pháp Toán cho Máy học (`CNS_CS1`)

* **Giảng viên hướng dẫn:** Lê Minh Thanh

* **Nhóm thực hiện:** Nhóm 3

* **Kho mã nguồn (GitHub):** <https://github.com/TrungThatsAll/Big-Project-Team-3>

## 1. Giới thiệu dự án

Dự án này cài đặt lại từ đầu các phương pháp toán học cốt lõi của Machine Learning bằng Python và NumPy cơ bản, tuân thủ quy trình **Vibe Coding có kiểm soát**. Trong quy trình này, AI hỗ trợ sinh mã theo từng bước nhỏ, còn sinh viên chịu trách nhiệm hoàn toàn về đặc tả bài toán (`spec.md`), xây dựng đáp án đối chiếu độc lập (Oracle), đọc hiểu thuật toán, kiểm thử tự động (`pytest`) và phản biện toán học.

Các thuật toán nền tảng dùng chung được tổng hợp trong tệp thư viện lõi `mathml.py` để các chương sau có thể tái sử dụng trực tiếp hàm của chương trước.

## 2. Thông tin thành viên & Tỷ lệ đóng góp

*(Tỷ lệ phần trăm tham gia dưới đây được cả nhóm thống nhất làm căn cứ tính điểm cá nhân theo quy định của học phần).*

| STT | Họ và tên | Mã số sinh viên | Phần phụ trách chính | Tỷ lệ đóng góp (%) | 
| ----- | ----- | ----- | ----- | ----- | 
| 1 | Trần Thành Trung *(Nhóm trưởng)* | `096207010307` | Tạo thư mục `flow/`, phụ trách Chương 4 và hoàn thiện báo cáo PDF | `100%` | 
| 2 | Phạm Trần Thịnh | `091206010016` | Phụ trách Chương 2 và Chương 6 | `100%` | 
| 3 | Nguyễn Phùng Dũng | `040207019258` | Phụ trách Chương 5 | `[90%]` | 
| 4 | Trần Khánh Duy | `072207012042` | Phụ trách Chương 3 | `100%` | 
| 5 | Nguyễn Minh Khải | `087206014134` | Phụ trách Chương 1 | `100%` | 

## 3. Khai báo công cụ AI & Liêm chính học thuật

Nhóm sử dụng AI như một công cụ hỗ trợ lập trình và gia sư toán học, tuân thủ nghiêm ngặt quy định khai báo minh bạch. Toàn bộ lịch sử tương tác tiêu biểu và quá trình gỡ lỗi đều được lưu lại đầy đủ trong các tệp nhật ký prompt của từng chương.

| Công cụ AI | Phiên bản / Mô hình | Mục đích sử dụng chính | 
| ----- | ----- | ----- | 
| **Gemini** | Gemini Neon | Thiết kế flow, sinh mã theo đặc tả (`spec.md`), rà soát lỗi toán học | 
| **Claude** | Claude | Sinh bộ kiểm thử tự động (unit test `pytest`) | 
| **ChatGPT** | ChatGPT | Hỗ trợ đối chiếu lý thuyết, kiểm tra các trường hợp và điều kiện biên | 

## 4. Cấu trúc kho mã (Repository Structure)

```
Big-Project-Team-3/
├── README.md                      # Tài liệu tổng quan, hướng dẫn cài đặt và chạy test
├── requirements.txt               # Danh sách thư viện môi trường
├── flow/                          # Phần A: Thiết lập quy trình Vibe Coding
│   ├── flow.png                   # Sơ đồ quy trình 9 bước và 3 Quality Gates
│   ├── RULES.md                   # Bộ quy tắc bắt buộc cho AI (System Rules)
│   ├── prompt_templates.md        # 4 mẫu prompt chuẩn (sinh hàm, giải thích, gỡ lỗi, tối ưu)
│   ├── checklist.md               # Bảng kiểm nghiệm thu Definition of Done
│   ├── risks.md                   # Danh mục rủi ro đặc thù Toán/ML và cách phòng ngừa
│   └── pivot/                     # Phần A7: Bài chạy thử nghiệm Pilot (Nhân ma trận)
└── chapters/                      # Phần B: Áp dụng quy trình vào 6 chương
    ├── ch1_linear_algebra/        # Chương 1: Ma trận – Định thức
    ├── ch2_vector_spaces/         # Chương 2: Không gian vector, ánh xạ tuyến tính
    ├── ch3_matrix_calculus/       # Chương 3: Giải tích ma trận
    ├── ch4_probability/           # Chương 4: Tổ hợp và Xác suất (kèm selfstudy.md)
    ├── ch5_optimization/          # Chương 5: Các bài toán tối ưu
    └── ch6_estimation/            # Chương 6: Đặc trưng mẫu và phương pháp ước lượng
```

## 5. Hướng dẫn cài đặt môi trường

Yêu cầu hệ thống: **Python 3.10 trở lên**.

### Bước 1: Clone kho mã và tạo môi trường ảo (Virtual Environment)

```bash
git clone https://github.com/TrungThatsAll/Big-Project-Team-3.git
cd Big-Project-Team-3

# Tạo và kích hoạt môi trường ảo
# Trên macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate

# Trên Windows:
python -m venv .venv
.venv\Scripts\activate
```

### Bước 2: Cài đặt thư viện cần thiết

```bash
pip install -r requirements.txt
```

*(Lưu ý: Các thư viện như `scikit-learn`, `scipy`, `sympy` chỉ được sử dụng trong các tệp kiểm thử làm Oracle đối chiếu độc lập, ngoại trừ `cvxopt` hoặc `scipy.optimize.linprog` được phép dùng để giải bài toán Quy hoạch tuyến tính/toàn phương ở Chương 5 theo đúng quy định).*

## 6. Cách chạy kiểm thử tự động (Một lệnh duy nhất)

Để kiểm chứng toàn bộ mã nguồn của phần Pilot và 6 chương, chạy lệnh duy nhất sau tại thư mục gốc:

```bash
pytest
```

Để xem chi tiết từng test case hoặc chạy riêng một chương (ví dụ Chương 4):

```bash
pytest -v chapters/ch4_probability/
```

## 7. Ví dụ chạy nhanh

### Chạy chương trình minh họa từng chương

Các chương lưu trữ tệp thực thi chính bên trong thư mục con `src/` để chạy đề mẫu, bài tập tự đặt và hỗ trợ nhập dữ liệu kiểm tra trực tiếp qua terminal:

```bash
# Trên macOS / Linux:
python3 chapters/ch4_probability/src/main_bai1.py

# Trên Windows (hoặc khi đã kích hoạt môi trường ảo .venv):
python chapters/ch4_probability/src/main_bai1.py
```

### Sử dụng trực tiếp thư viện lõi `mathml.py`

```python
import numpy as np
from mathml import bayes_theorem, CategoricalNaiveBayes

# 1. Tính xác suất hậu nghiệm theo Định lý Bayes
priors = np.array([0.3, 0.5, 0.2])
likelihoods = np.array([0.02, 0.03, 0.05])
p_b, posteriors = bayes_theorem(priors, likelihoods)
print(f"P(B) = {p_b:.4f}, Hậu nghiệm = {np.round(posteriors, 4)}")

# 2. Huấn luyện và dự đoán bằng Categorical Naive Bayes tự cài
X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_train = np.array([0, 0, 1, 1])
clf = CategoricalNaiveBayes(alpha=1.0).fit(X_train, y_train)
print("Dự đoán xác suất cho [0, 0]:", clf.predict_proba(np.array([[0, 0]])))
```

## 8. Tóm tắt nội dung các phần & 6 chương

| Phần / Chương | Nội dung trọng tâm đã cài đặt | Thư mục tương ứng | 
| ----- | ----- | ----- | 
| **Phần A (Flow)** | Quy trình 9 bước, 3 Quality Gates, `RULES.md`, 4 mẫu prompt, rủi ro, Pilot | `flow/` | 
| **Chương 1** | Phép toán ma trận, định thức (Laplace & Gauss), hạng, nghịch đảo Gauss–Jordan | `chapters/ch1_linear_algebra/` | 
| **Chương 2** | Độc lập tuyến tính, các chuẩn, đổi cơ sở, Gram–Schmidt, trị riêng, Cholesky, PCA | `chapters/ch2_vector_spaces/` | 
| **Chương 3** | Sai phân tiến/trung tâm, Gradient/Jacobian/Hessian, bảng đạo hàm ma trận, Taylor | `chapters/ch3_matrix_calculus/` | 
| **Chương 4** | Tổ hợp an toàn, Bayes & Monte Carlo, 5 phân phối, LLN/CLT, Vector 2D, MVN, Naive Bayes | `chapters/ch4_probability/` | 
| **Chương 5** | Kiểm tra lồi, Quy hoạch tuyến tính/toàn phương, Gradient Descent, Newton, Lagrange | `chapters/ch5_optimization/` | 
| **Chương 6** | Đặc trưng mẫu, Khoảng tin cậy & độ phủ, OLS, MLE, MAP (Beta–Bernoulli) | `chapters/ch6_estimation/` | 
