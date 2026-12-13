# Checklist (đối chiếu flow/checklist.md)

- [x] Có spec công thức, đầu vào/đầu ra và biên (giả định cần xác nhận).
- [x] Có oracle độc lập và minh chứng test trước/sau.
- [x] Mã tự cài GD/Newton không dùng minimize, sklearn; LP linprog/QP CVXOPT là ngoại lệ.
- [x] Kiểm tra không sửa dữ liệu gốc ở các ca đại diện.
- [ ] Chuẩn hóa toàn bộ docstring/PEP8 và review từng hàm; còn các docstring helper ngắn.
- [x] Bổ sung biên NaN, shape, PSD, phân số, không hội tụ, đa giác suy biến.
- [ ] 100% unit test: CVXOPT skipped; chưa đủ 2 chuẩn + 2 biên + 1 random riêng cho mọi hàm.
- [x] Các oracle đã chạy thỏa ngưỡng test tương ứng.
- [ ] Sinh viên tự giải thích bằng lời mình.
- [x] Có PROMPT_LOG (trích thực, không giả lập lịch sử).
- [ ] Commit/PR/merge trên GitHub; chưa xác minh trạng thái live.

Các cổng còn lại: CVXOPT, test từ root Ch4/pilot và bản sao Ch5 ở Ch6, kiểm Windows, review Trung. Không tự đánh dấu hoàn thành 100%.

- [ ] Chạy `python -m chapters.ch5_optimization.scripts.verify_cvxopt` và lưu log PASS trên máy có backend thật.

- [x] Chế độ portable đã chạy Linux, 85 pass; 4 native skip, chưa nghiệm thu native.
- [ ] Kiểm thử cài tự động trên Windows/macOS và chạy strict.

- [x] Đối chiếu slide PDF Ch5 (trang 2–13), bổ sung vận tải mở thiếu cung, xác nhận cắt đúng nhu cầu.
- [x] Đồng bộ đường dẫn mới snapshot 04cbe0b, giữ Ch6 và flow.
- [ ] Trung xác nhận xử lý test Ch5 sao chép trong Ch6 và import Ch4/pilot khi muốn chạy pytest root duy nhất.
