# Prompt theo đúng Flow 9 bước – Chương 1

Các prompt dưới đây được chuẩn bị theo mẫu chung trong `flow/prompt_templates.md`. Khi thực hiện thật, lưu nguyên văn prompt đã gửi và phản hồi AI vào `PROMPT_LOG.md`.

## Bước 3 – Sinh hàm nhỏ (lặp từng hàm)

### Prompt 1: phép nhân ma trận
Bạn là trợ giảng lập trình Phương pháp toán cho Machine Learning. Đọc `flow/RULES.md` và `spec.md`. Chỉ viết hàm `multiply(A, B)` theo công thức C[i,j]=Σ_k A[i,k]B[k,j]. A có shape (m,n), B có shape (n,p), đầu ra (m,p). Kiểm tra ndim và shape, không mutate đầu vào. Không dùng `@`, `np.dot`, `np.matmul` hoặc hàm linalg. Trước code hãy nêu thuật toán, giả định, độ phức tạp và 5 test (3 chuẩn, 2 biên). Thêm type hints và NumPy-style docstring.

### Prompt 2: định thức Gauss
Chỉ cài `determinant_gauss(A, tol=1e-12)` theo spec. Dùng partial pivoting; khi đổi hai hàng phải đổi dấu định thức. Không dùng hàm định thức có sẵn. Trình bày thuật toán trước code, giải thích trường hợp pivot gần 0, nêu độ phức tạp và test ma trận cần đổi hàng, ma trận suy biến, ma trận 1×1.

### Prompt 3: Gauss–Jordan
Chỉ cài `inverse_gauss_jordan(A, tol=1e-12)` trên ma trận ghép [A|I]. Chọn pivot lớn nhất theo trị tuyệt đối trong cột, chuẩn hóa pivot và khử các hàng còn lại. Ma trận không vuông hoặc suy biến phải ném ValueError. Không dùng np.linalg.inv/solve. Cung cấp giải thích và test biên.

## Bước 5 – Đọc hiểu
Dựa trên mã `src/ch1.py`, giải thích từng vòng lặp và biến trung gian của hàm đang xét; liên hệ từng dòng với công thức trong spec; chỉ ra cách xử lý pivot, tol, shape và vì sao input không bị thay đổi. Không viết lại toàn bộ chương.

## Bước 7 – Debug
Dán đúng hàm, input lỗi, actual, expected từ Oracle và traceback. Hãy chẩn đoán nguyên nhân gốc trước; phân biệt lỗi công thức, sai shape/broadcasting, pivot hoặc sai số. Sau đó mới đưa bản sửa nhỏ nhất và một regression test khóa lỗi.

## Bước 8 – Refactor
Chỉ refactor hàm đã pass toàn bộ test. Giữ nguyên API và kết quả; không thêm hàm cấm; bổ sung type hints/docstring/PEP 8. Chạy lại toàn bộ test sau refactor.
