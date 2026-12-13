# Mẫu Prompt Chuẩn (Prompt Templates)

## 1\. Tình huống 1: Sinh hàm mới (Code Generation):

## **Vai trò: Trợ giảng lập trình Phương pháp toán cho Machine Learning bằng Python.**

Bối cảnh: Tôi đang xây dựng thư viện \[tên\_hàm\]  thuộc Chương \[X\] từ đầu chỉ bằng Python 3.10+ và NumPy cơ bản.  
Nhiệm vụ: Viết hàm \`\[tên\_hàm\](\[tham\_số\])\` cho Chương \[số chương\] \- \[tên phương pháp\].  
Đặc tả toán học:  
\- Công thức: \[ghi rõ công thức toán\]  
\- Đầu vào: \[tên biến, kiểu dữ liệu, kích thước/shape\]  
\- Đầu ra: \[tên biến, kiểu dữ liệu, kích thước/shape\]  
\- Trường hợp biên cần xử lý: \[ví dụ: ma trận suy biến det=0, pivot=0, n=1...\]  
Ràng buộc nghiêm ngặt:  
\- TUYỆT ĐỐI KHÔNG dùng: \[liệt kê hàm bị cấm, ví dụ: np.linalg.inv, np.dot, @, scipy...\]  
\- Bắt buộc có type hints đầy đủ, docstring (ghi rõ công thức toán và độ phức tạp thuật toán), không làm biến đổi (mutate) mảng đầu vào.  
Yêu cầu đầu ra:  
1\. Nêu tóm tắt các bước thuật toán và giả định toán học TRƯỚC khi viết mã.  
2\. Cung cấp mã nguồn sạch của hàm.  
3\. Đề xuất 5 test case bằng pytest (gồm 3 trường hợp chuẩn đối chiếu với \[tên hàm Oracle\] và 2 trường hợp biên).

# 2\. Tình huống 2: Đọc – Hiểu – Giải thích mã (Code Explanation):

Vai trò: Giảng viên giải thích thuật toán toán học và lập trình tính toán khoa học.  
Bối cảnh: Tôi vừa có đoạn mã cài đặt thuật toán \[tên phương pháp\] dưới đây và cần đối chiếu từng bước lập trình với lý thuyết toán học.  
Mã nguồn:  
\`\`\`python  
\[dán đoạn mã của hàm vào đây\]  
Yêu cầu:

1. Giải thích từng khối lệnh chính trong mã tương ứng với bước biến đổi toán học nào trong công thức \[viết công thức\].

2. Giải thích ý nghĩa hình học/đại số của các biến trung gian \[tên biến quan trọng\].

3. Chỉ ra những điểm xử lý liên quan đến ổn định số học (sai số làm tròn, chia cho 0, tràn số) nếu có trong đoạn mã trên.

## 3\. Tình huống 3: Gỡ lỗi và Phân tích nguyên nhân (Debugging):

Dùng ở Bước 7 khi chạy pytest bị sai kết quả hoặc sai số vượt ngưỡng  
Vai trò: Chuyên gia gỡ lỗi thuật toán số học và kiểm thử phần mềm Python/NumPy.  
Bối cảnh: Hàm \`\[tên\_hàm\]\` cài đặt \[tên phương pháp\] đang bị lỗi khi chạy kiểm thử với Oracle.  
Mã nguồn hiện tại:  
\`\`\`python  
\[dán mã bị lỗi\]

- Đầu vào: \[dán input cụ thể gây lỗi\]  
- Kết quả thực tế hàm trả về: \[actual output / thông báo Traceback\]  
- Kết quả kỳ vọng (từ Oracle / tính tay): \[expected output\] Yêu cầu:  
1. Phân tích nguyên nhân gốc rễ (lỗi công thức toán, lỗi sai chiều ma trận/broadcasting, hay lỗi sai số làm tròn).  
2. Giải thích ngắn gọn tại sao lỗi này xảy ra với đầu vào trên.  
3. Cung cấp phiên bản mã đã sửa lỗi (vẫn tuân thủ nghiêm ngặt danh sách hàm bị cấm) và bổ sung 1 test case để khóa lỗi này không tái diễn.

## 4\. Tình huống 4: Tối ưu và Tái cấu trúc mã (Refactoring & Optimization):

Dùng ở Bước 8 sau khi mã đã pass toàn bộ test để làm sạch và chuẩn hóa thư viện  
Vai trò: Kỹ sư phần mềm chuyên viết thư viện tính toán khoa học sạch và tối ưu.  
Bối cảnh: Hàm \`\[tên\_hàm\]\` dưới đây đã vượt qua toàn bộ unit test, nhưng cần được tái cấu trúc để tích hợp vào gói thư viện dùng chung \`mlmath/ch\[số\]/\`.  
Mã nguồn hiện tại:  
\`\`\`python  
\[dán mã đã chạy đúng\]  
Yêu cầu:

1. Kiểm tra và loại bỏ các biến thừa, vòng lặp lồng nhau không cần thiết (ưu tiên vector hóa bằng các phép toán cơ bản của NumPy nếu quy định chương cho phép).

2. Chuẩn hóa tên biến khớp với ký hiệu toán học trong spec.md, hoàn thiện docstring theo chuẩn NumPy/Google style.

3. Đảm bảo giữ nguyên 100% hành vi đầu vào/đầu ra và không phá vỡ các test hiện có.

