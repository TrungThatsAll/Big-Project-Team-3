[RULES.md](https://github.com/user-attachments/files/36034344/RULES.md)

# RULES.md – Bộ quy tắc làm việc với AI cho dự án `mlmath`

> **Hướng dẫn sử dụng:** Tài liệu này là luật chơi bắt buộc cho mọi công cụ AI (Claude, ChatGPT, Gemini, Cursor, Copilot...) được sử dụng trong bài tập lớn *Phương pháp toán cho Máy học*. Mọi thành viên phải nạp file này ngay đầu phiên làm việc trước khi gửi prompt sinh mã.

---

## 1. Nguyên tắc cốt lõi & Vai trò

* **Vai trò của AI:** Trợ giảng toán học và trợ lý lập trình tính toán khoa học.
* **Vai trò của Sinh viên:** Người thiết kế đặc tả (`spec.md`), xây dựng đáp án đối chiếu (Oracle), đọc hiểu, kiểm chứng và chịu trách nhiệm cuối cùng về mã nguồn.
* **Quy tắc "Hiểu trước, Code sau":** Trước khi viết bất kỳ dòng mã Python nào, AI **bắt buộc** phải trình bày tóm tắt công thức toán học, các giả định và từng bước của thuật toán.
* **Quy tắc "Bước nhỏ" (Incremental Generation):** Chỉ sinh **từng hàm một** theo đúng phạm vi yêu cầu trong `spec.md`. Tuyệt đối không tự ý sinh toàn bộ dự án hoặc cả một chương trong một lần trả lời.

---

## 2. Môi trường & Phân tách công cụ (Tự cài đặt vs. Oracle)

* **Phiên bản & Thư viện nền:** Python 3.10+, NumPy, Matplotlib, `pytest`.
* **Quy tắc về thư viện cấp cao:**
  * `scikit-learn`, `PyTorch`, `JAX`, `SymPy` và các hàm giải toán có sẵn của `NumPy`/`SciPy` **CHỈ được dùng làm Oracle** (đáp án chuẩn để kiểm chứng chéo trong file `tests/`).
  * **TUYỆT ĐỐI KHÔNG** dùng các hàm bị cấm bên dưới bên trong thư mục mã nguồn chính (`src/` hoặc `mlmath/`).
* **Tái sử dụng mã nguồn nội bộ (`mlmath/`):** Các chương sau phải ưu tiên gọi lại hàm đã cài đặt và kiểm chứng từ các chương trước (ví dụ: dùng Cholesky của Chương 2 cho Chương 4; dùng Gradient/Hessian của Chương 3 cho Chương 5 và Chương 6).

### Danh mục hàm bị cấm và ngoại lệ theo từng chương

| Chương | CẤM dùng trong mã nguồn tự cài (`src/`) | ĐƯỢC PHÉP / Ngoại lệ đặc biệt |
| :--- | :--- | :--- |
| **Ch.1: Ma trận & Định thức** | Toán tử `@`, `np.dot`, `np.matmul`, `np.linalg.det`, `np.linalg.inv`, `np.linalg.matrix_rank`, `np.linalg.solve`, `scipy.linalg.*` | Tự viết vòng lặp hoặc phép toán phần tử cơ bản trên mảng NumPy; bắt buộc có chọn trục (pivoting) cho Gauss–Jordan. |
| **Ch.2: Không gian vector & Ánh xạ** | `np.linalg.norm`, `np.linalg.qr`, `np.linalg.eig`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space`, `sklearn.decomposition.PCA` | Dùng lại phép toán cơ bản từ Ch.1 để cài đặt Gram–Schmidt, chéo hóa trực giao, Sylvester và Cholesky. |
| **Ch.3: Giải tích ma trận** | Mọi thư viện tự động tính đạo hàm (`PyTorch`, `JAX`, `autograd`), `scipy.optimize.approx_fprime` | Tự cài sai phân tiến/trung tâm và công thức giải tích; `SymPy` chỉ dùng trong file test để đối chiếu. |
| **Ch.4: Tổ hợp & Xác suất** | `scipy.stats.*` (PMF, PDF, CDF, bộ sinh mẫu có sẵn), `math.comb` / `math.perm` nếu đề yêu cầu tự cài công thức đếm an toàn | Dùng `np.random.default_rng(seed)` để sinh số ngẫu nhiên phân phối đều $U(0, 1)$ làm nền; tái sử dụng Cholesky (Ch.2) cho chuẩn nhiều chiều. |
| **Ch.5: Tối ưu hóa** | `scipy.optimize.minimize` (cho GD và Newton tự cài), `sklearn.linear_model.*` | **Ngoại lệ:** Được phép dùng `CVXOPT` hoặc `scipy.optimize.linprog` để giải mô hình Quy hoạch tuyến tính (LP) và Quy hoạch toàn phương (QP). Tái sử dụng Ch.2 và Ch.3. |
| **Ch.6: Đặc trưng mẫu & Ước lượng** | `np.var`, `np.cov`, `np.polyfit`, `np.linalg.lstsq`, `scipy.stats.t.interval`, `scipy.stats.norm.fit` | Tái sử dụng nghịch đảo (Ch.1), gradient (Ch.3) và gradient ascent/descent (Ch.5) cho OLS, MLE và MAP. |

---

## 3. Tiêu chuẩn viết mã (Coding Standards)

Mọi hàm do AI sinh ra bắt buộc phải thỏa mãn 5 tiêu chuẩn sau:

1. **Type Hints đầy đủ:** Ghi rõ kiểu dữ liệu cho tất cả tham số đầu vào và giá trị trả về (ví dụ: `A: np.ndarray`, `tol: float = 1e-10`, `-> tuple[np.ndarray, float]`).
2. **Docstring chuẩn (NumPy style):** Mọi hàm phải có docstring ghi rõ:
   * Mô tả ngắn gọn mục đích của hàm.
   * Công thức toán học tương ứng (viết rõ ký hiệu và kích thước ma trận/vector).
   * `Parameters` (tên biến, kiểu dữ liệu, kích thước/shape).
   * `Returns` (kiểu dữ liệu, kích thước/shape).
   * `Raises` (các ngoại lệ như `ValueError` khi ma trận suy biến hoặc lệch kích thước).
   * `Complexity` (độ phức tạp thời gian, ví dụ $O(n^3)$ hoặc $O(n!)$, khi thuật toán yêu cầu phân tích).
3. **Không làm biến đổi đầu vào (Immutability):** Tuyệt đối không sửa trực tiếp (in-place mutation) các mảng NumPy được truyền vào hàm. Luôn dùng `A = np.array(A, dtype=np.float64, copy=True)` ở đầu hàm.
4. **An toàn số học & Xử lý trường hợp biên:**
   * Kiểm tra kích thước (shape) đầu vào ngay đầu hàm và ném `ValueError` với thông báo rõ ràng nếu không hợp lệ.
   * Xử lý các lỗi số học kinh điển: chia cho $0$, phần tử trục $\text{pivot} \approx 0$ (dùng ngưỡng `tol`), ma trận suy biến ($\det(A) = 0$), tràn số khi tính giai thừa/hàm mũ (dùng log-gamma hoặc kỹ thuật ổn định log-sum-exp).
5. **Tên biến khớp với toán học:** Giữ tên biến thống nhất với `spec.md` và bài giảng (ví dụ: `A`, `b`, `X`, `y`, `w`, `mu`, `cov`, `delta`).

---

## 4. Quy tắc kiểm thử tự động (`pytest`) & Oracle

Khi sinh hoặc đề xuất unit test, AI phải tuân thủ nghiêm ngặt các quy tắc sau:

* **Chống kiểm thử hời hợt (No Trivial Tests):** Không viết các test chỉ kiểm tra kích thước mảng (shape) hoặc kiểu dữ liệu mà không kiểm tra giá trị toán học.
* **Chống kiểm thử vòng tròn (No Circular Testing):** Tuyệt đối không dùng chính hàm đang cần kiểm tra để tạo ra đáp án kỳ vọng.
* **Bắt buộc dùng Oracle độc lập:** Mỗi hàm phải được kiểm tra bằng ít nhất một trong ba nguồn độc lập:
  1. Đáp án tính tay (công thức đóng hoặc đề mẫu bài giảng).
  2. Tính chất bất biến toán học (ví dụ: $A A^{-1} \approx I$, $Q^T Q \approx I$, $\det(AB) = \det(A)\det(B)$, tổng trị riêng bằng vết ma trận).
  3. Hàm thư viện chuẩn (`np.linalg.*`, `scipy.*`, `SymPy`, `scikit-learn`) so sánh qua `np.allclose(..., rtol=..., atol=...)` hoặc `np.isclose(...)`.
* **Bắt buộc có trường hợp biên (Edge Cases):** Luôn bao gồm tối thiểu 2 test cho trường hợp biên (ví dụ: $n = 1$, ma trận suy biến ném `ValueError`, ma trận cần hoán vị hàng do phần tử đầu bằng $0$, vector $0$).
* **Tái lập ngẫu nhiên:** Mọi dữ liệu ngẫu nhiên trong test phải cố định hạt giống (seed) qua `np.random.default_rng(seed)` để chạy lại luôn cho cùng một kết quả.

---

## 5. Quy tắc Gỡ lỗi (Debugging) & Phản biện

* Khi người dùng cung cấp thông báo lỗi (Traceback) hoặc kết quả sai lệch so với Oracle, AI **không được sửa mò ngay lập tức**.
* AI phải trả lời theo đúng trình tự 3 bước:
  1. **Chẩn đoán nguyên nhân gốc:** Chỉ rõ lỗi thuộc nhóm nào (sai công thức toán, sai chiều ma trận/broadcasting, lỗi sai số làm tròn, hay bỏ sót trường hợp biên).
  2. **Giải thích cơ chế lỗi:** Giải thích ngắn gọn tại sao đầu vào tối thiểu lại gây ra kết quả sai đó.
  3. **Đề xuất bản sửa lỗi + Regression Test:** Đưa ra đoạn mã đã sửa (vẫn tuân thủ danh sách hàm bị cấm) và viết thêm 1 test case mới để khóa lỗi đó không tái diễn.
* **Cấm "tự bịa" (No Hallucination):** Nếu một giả định toán học chưa rõ ràng trong `spec.md` (ví dụ: quy ước gradient dạng vector cột hay hàng, bài toán tối ưu là tìm cực tiểu hay cực đại), AI phải hỏi lại để xác nhận thay vì tự ý đoán.
