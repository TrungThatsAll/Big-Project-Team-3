# Biên bản thực hiện Flow 9 bước – Chương 1

| Bước | Nội dung | Tài liệu / kết quả | Trạng thái hiện tại |
|---|---|---|---|
| 1 | Đặc tả bài toán | `spec.md`: hàm, shape, công thức, biên | Hoàn thành bản nháp |
| 2 | Chốt Oracle | `spec.md`: tính tay 4 bài, tính chất bất biến | Hoàn thành bản nháp, cần nhóm duyệt |
| Quality Gate 1 | Có spec + Oracle? | Đã có cả hai trong spec | Đạt về tài liệu; nhóm xác nhận trước khi code chính thức |
| 3 | Viết prompt | `prompts.md`, theo `flow/prompt_templates.md` | Có prompt mẫu |
| 4 | AI sinh mã từng hàm | `src/ch1.py` | Có bản cài đặt; nhóm rà soát từng hàm |
| 5 | Đọc – hiểu – tự giải thích | `analysis.md` | Có tài liệu hỗ trợ; mỗi thành viên phải tự giải thích |
| Quality Gate 2 | Giải thích được? | Không thể xác nhận thay sinh viên | Chưa xác nhận |
| 6 | Chạy pytest + so Oracle | `tests/test_ch1.py`, `TEST_RESULT.md` | 11/11 test hiện có pass |
| 7 | Gỡ lỗi | Quy trình ghi trong `analysis.md` và prompt debug trong `prompts.md` | Chỉ thực hiện nếu phát sinh fail; không bịa lỗi |
| Quality Gate 3 | Pass 100%, sai số nhỏ? | 11/11 test hiện có pass; ngưỡng atol=1e-8, rtol=1e-6 | Đạt trên bộ test hiện có; chưa xác nhận checklist từng hàm |
| 8 | Dọn mã, docstring, README | `src/ch1.py`, README | Đã chuẩn hóa bản đầu |
| 9 | Phản tư + PROMPT_LOG | `PROMPT_LOG.md` | Có khung và hoạt động đã biết; cần log AI thực tế bổ sung |

## Kết luận nghiệm thu
Không tuyên bố toàn bộ chương đã nghiệm thu cuối cùng. Các phần còn phụ thuộc nhóm: duyệt spec/Oracle trước khi nhận code, tự giải thích để xác nhận Gate 2, bổ sung test theo checklist 11 tiêu chí cho từng hàm, ghi log prompt AI thực tế, chạy trên máy nhóm và commit Git.
