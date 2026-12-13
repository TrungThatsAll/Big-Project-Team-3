# Flow thực hiện

1. Đọc đề gốc, RULES và checklist; đối chiếu 4 bài, 20 test cũ.
2. Chốt giả định, công thức, oracle trong spec; bổ sung test kiểm phần còn thiếu và test lỗi cũ.
3. Triển khai các nhóm convexity, optimizer, model; tái sử dụng Ch2/Ch3, LP/QP theo ngoại lệ.
4. Chẩn đoán regression, sửa mã cũ giữ API, chạy lại test; log trước/sau ở evidence.
5. Vẽ đồ thị demo, kiểm tra tích hợp Ch3 và pilot, kiểm tra namespace riêng Ch4.
6. Đóng gói các file thay đổi; chưa commit lên repo nhóm, chưa có review của Trung và chưa thực thi CVXOPT.

Đây là nhật ký thực của đợt cập nhật AI hỗ trợ, không tuyên bố từng hàm đã được sinh viên phê duyệt hoặc commit riêng. Xem CHECKLIST_CH5.md.

Kiểm tra thêm trên bản sao tách biệt: định danh module Ch4 theo namespace, giữ fallback khi chạy main trực tiếp, bổ sung đường dẫn root cho pytest.ini của Ch4. Toàn bộ test chạy với importlib: 633 pass, 1 skipped CVXOPT. Đề xuất riêng, chỉ Trung/người phụ trách Ch4 quyết định áp dụng.
