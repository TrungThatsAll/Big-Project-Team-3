# PROMPT_LOG – Chương 1

> Trung thực về bằng chứng: tài liệu này ghi lại prompt mẫu và việc hỗ trợ tạo bản nháp trong ChatGPT. Nhóm cần bổ sung ảnh chụp/log nguyên văn từ công cụ AI mà từng thành viên thực sự dùng; không ghi nhận phản hồi giả hoặc lỗi AI giả định như sự kiện đã xảy ra.

| Lượt | Bước Flow | Nội dung | Trạng thái bằng chứng |
|---|---|---|---|
| 1 | Bước 1–2 | Xây dựng spec và Oracle tính tay cho 4 bài | Đã soạn trong `spec.md`; nhóm cần duyệt |
| 2 | Bước 3 | Prompt sinh hàm nhân ma trận | Prompt mẫu trong `prompts.md`; cần dán log thực tế |
| 3 | Bước 3 | Prompt sinh định thức Gauss | Prompt mẫu trong `prompts.md`; cần dán log thực tế |
| 4 | Bước 3 | Prompt sinh Gauss–Jordan | Prompt mẫu trong `prompts.md`; cần dán log thực tế |
| 5 | Bước 5 | Prompt giải thích thuật toán | Prompt mẫu; từng thành viên cần ghi phần tự giải thích |
| 6 | Bước 7 | Mẫu debug và regression test | Chỉ ghi lỗi thực tế nếu phát sinh; không bịa lỗi |
| 7 | Bước 8 | Prompt refactor sau khi pass test | Chưa thực hiện nếu chưa có log xác nhận |

## Bằng chứng cần bổ sung
- Công cụ AI và phiên bản/model, ngày thực hiện.
- Prompt nguyên văn và phản hồi AI nguyên văn cho tối thiểu hai lượt.
- Ít nhất một phản hồi yếu/sai thực tế (nếu có), phân tích vì sao sai và cách nhóm kiểm chứng/sửa.
- Ảnh chụp màn hình hoặc file log có thể đối chiếu.

## Nhật ký bổ sung thực tế – 12/12/2026 (giờ Việt Nam)

Công cụ: ChatGPT, GPT-6.2. Đây là các lượt thực sự có trong cuộc trò chuyện hiện tại; các prompt mẫu ở phần trên không được tính là lượt đã gửi. Các kết quả dưới đây là tóm tắt, không phải bản chép nguyên văn phản hồi dài.

### CH1-R01 – Rà soát trước nộp
- Prompt nguyên văn của Khải: `v thì file t đã nộp đc ch hay cần sửa và bổ sung gì k` (kèm ZIP).
- Kết quả AI: xác định còn thiếu benchmark, bài tự đặt rõ ràng, kiểm thử gần suy biến và dung sai tương đối; đề xuất bổ sung regression. Không đánh dấu nghiệm thu.
- Kiểm chứng lại trong phiên sửa: bộ test cũ + test Oracle bổ sung có 119 pass, nhưng test hồi quy riêng cho scale có 6 fail/17 pass. Vậy 119 pass không đủ để kết luận xử lý số học đúng.

### CH1-R02 – Yêu cầu hoàn thiện bản cập nhật
- Prompt nguyên văn của Khải: `v giờ m tạo bản mới đã kiểm thử xong đúng yêu cầu nảy g đi`
- Ngữ cảnh đã gửi: đề giảng viên, flow 9 bước/3 gate, RULES.md, checklist.md, prompt_templates.md, risks.md, mathml.py và ZIP Chapter 1.
- Oracle trước khi chỉnh hàm trong phiên này: det(sA)=s² det(A) cho A 2×2; rank(sA)=rank(A); (sA)⁻¹=A⁻¹/s; nghiệm hệ không đổi khi cả A và b cùng nhân s. So sánh với NumPy trong tests. Regression viết và chạy trước sửa.
- Phản hồi AI/bản sửa: giữ API, thay dung sai tuyệt đối bằng pivot trên ma trận chuẩn hóa, sửa lần lượt determinant_gauss, rank_gauss, inverse_gauss_jordan, inverse_adjugate và solve_linear_system; kiểm tra dữ liệu hữu hạn, docstring; thêm ví dụ, benchmark, tài liệu.
- Kiểm chứng: 6 regression fail trước sửa; 142 test pass ngay sau sửa; thêm ví dụ và kiểm tra khác, 160 test pass. Xem TEST_RESULT.md.

### Phản hồi AI chưa tốt có bằng chứng
Lượt trước khi hoàn thiện, AI đã cung cấp `test_ch1_oracles.py` và báo `119/119` test pass. Bộ test do AI bổ sung chưa có trường hợp ma trận điều kiện tốt với toàn bộ phần tử rất nhỏ, và dùng atol=1e-8 có thể chấp nhận định thức nhỏ bị tính nhầm thành 0. Đây là thiếu sót thực tế của phản hồi/bộ kiểm thử AI trước đó, không phải một prompt hoặc lỗi được bịa ra. Bằng chứng: chạy bộ cũ cho 119 pass; chạy regression riêng cho 6 fail, sau sửa tất cả pass. Bài học: thiết kế oracle theo thang đo, đối chiếu giá trị tuyệt đối/tương đối phù hợp, không đánh đồng số lượng test với độ đúng. Có thể đính kèm ảnh/log cuộc trò chuyện để kiểm chứng. Prompt gốc ở lượt AI bổ sung test cần người dùng xuất lại nếu giảng viên yêu cầu nguyên văn đầy đủ.

### Việc sinh viên cần xác nhận
- Tự duyệt đặc tả và giải thích từng hàm, ghi bằng lời của mình.
- Bổ sung log gốc của phiên viết code đầu tiên nếu có; không khai nhận đã chốt oracle trước lần sinh mã ban đầu khi không có bằng chứng.
- Ghi tỷ lệ tham gia và phản tư cá nhân vào báo cáo chung.
