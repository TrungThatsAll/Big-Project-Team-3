# Nhật Ký Prompt (Prompt Log) – Báo Cáo Phản Tư Vibe Coding (Mục C2)

## Viết Báo cáo Phản tư Vibe Coding toàn dự án (Mục C2, PDF)

* **Tài liệu đầu vào đính kèm:** `reflection.pdf` (Báo cáo phản tư Chương 1) và `Bao_cao_C2_Phan_tu_Vibe_Coding_Nhom_3.docx` (Tổng hợp phản tư Nhóm 3), kết hợp với dữ liệu thực hành Chương 4 trong phiên chat.

* **Prompt nguyên văn:**
  > *"dựa trên 2 tài liệu phản tư từ chương khác phản tư này và phản tư từ chính chương này hãy hoàn thành yêu cầu sau :C2. Báo cáo phản tư vibe coding (3–4 trang):*
  > *Thống kê: số prompt, tỷ lệ mã AI sinh đúng ngay lần đầu, số lỗi toán học/lỗi số học/lỗi API phát hiện được, và phát hiện bằng bước nào của flow.*
  > *5 lỗi đáng nhớ nhất của AI: mô tả, nguyên nhân, cách phát hiện, cách sửa.*
  > *Những prompt hiệu quả nhất và vì sao; thay đổi nào của flow ở Phần A sau khi thực hành, kèm lý do.*
  > *Ranh giới: việc gì nên tự làm, việc gì nên giao cho AI trong học toán cho ML?. trả về file pdf"*

* **Kết quả trả về:** Sinh báo cáo định dạng xuất PDF `bao_cao_c2_phan_tu_vibe_coding.html` gồm đầy đủ 4 phần:
  1. **Thống kê định lượng:** 45 lượt prompt toàn dự án (580/580 test PASS tại bản tích hợp `0fbae00c`), tỷ lệ sinh đúng ngay lần đầu $3/10$ ($30\%$) trên mẫu có log đầy đủ, phân loại 16 lỗi gốc (5 toán học, 4 số học, 7 API/hợp đồng) tập trung phát hiện tại Bước 5–7.
  2. **5 lỗi đáng nhớ nhất của AI:** Lỗi dung sai tuyệt đối phụ thuộc thang đo ở 5 hàm/6 ca FAIL (Ch1); đếm nhầm pivot ở khối `I` khi nhận diện ma trận suy biến (Ch2); nhầm chiều layout Jacobian (Ch3); phương án cắt vật liệu dư nhu cầu (Ch5); underflow hàm mũ gây `NaN` và bài học áp dụng Log-Sum-Exp sang Chương 4 (Ch6 & Ch4).
  3. **Đánh giá Prompt & Điều chỉnh Flow Phần A:** Phân tích 3 nhóm prompt hiệu quả (đặc tả chặt, debug đầu vào tối thiểu, rà soát theo `RULES.md`), cảnh báo prompt mơ hồ và đề xuất 4 bổ sung thực tế cho các bước/cổng của Flow.
  4. **Ranh giới Con người – AI:** Phân định rõ các đầu việc sinh viên bắt buộc tự làm, việc có thể giao AI hỗ trợ và việc tuyệt đối không giao phó.