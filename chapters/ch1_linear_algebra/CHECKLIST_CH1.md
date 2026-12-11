# Checklist nghiệm thu Chapter 1 – Linear Algebra

Căn cứ nghiệm thu: `flow/checklist.md`, `flow/RULES.md` và yêu cầu Chapter 1 trong đề bài của giảng viên.

## 1. Definition of Done

- [x] **1. Đặc tả bài toán:** Có đầy đủ công thức toán học, đầu vào, đầu ra, kích thước ma trận, dung sai và trường hợp biên trong `spec.md`.
- [ ] **2. Oracle độc lập:** Có phương pháp kiểm chứng bằng kết quả tính tay, tính chất toán học và thư viện chuẩn NumPy. Cần xác nhận trình tự xây dựng Oracle ban đầu.
- [x] **3. Tuân thủ quy định thư viện:** Không sử dụng các hàm giải toán bị cấm trong mã nguồn tự cài đặt.
- [x] **4. Bảo toàn dữ liệu đầu vào:** Các thuật toán không làm thay đổi dữ liệu gốc trong những trường hợp đã kiểm thử.
- [ ] **5. Tiêu chuẩn mã nguồn:** Có type hints, docstring chuẩn NumPy và phân tích độ phức tạp thuật toán. Cần hoàn tất rà soát PEP 8.
- [x] **6. Xử lý trường hợp biên:** Kiểm tra kích thước ma trận, pivot, ma trận suy biến, gần suy biến và dung sai số học.
- [x] **7. Kiểm thử tự động:** 160/160 test PASS, bao gồm kiểm thử thông thường, trường hợp biên, dữ liệu ngẫu nhiên và regression test.
- [x] **8. Kiểm chứng sai số:** Kết quả đối chiếu Oracle đáp ứng ngưỡng dung sai của từng phép kiểm thử.
- [ ] **9. Đọc hiểu mã nguồn:** Có tài liệu phân tích và giải thích 20 hàm, công thức toán học, ví dụ tính tay và ứng dụng thực tế trong `giai_thich_code.md`.
- [ ] **10. Nhật ký Prompt:** Có tài liệu ghi nhận quá trình sử dụng AI, kiểm chứng, phát hiện lỗi, khắc phục và bài học kinh nghiệm. Cần hoàn thiện lịch sử prompt ban đầu.
- [ ] **11. Quản lý mã nguồn:** Mã nguồn, tài liệu và kết quả kiểm thử được quản lý bằng GitHub. Cập nhật trạng thái khi hoàn tất commit bản cuối và rà soát lịch sử commit.

## 2. Cổng chất lượng (Quality Gates)

| Cổng chất lượng | Nội dung kiểm chứng | Kết quả |
|---|---|---|
| Gate 1 | Đặc tả bài toán và Oracle độc lập | Đã có tài liệu đặc tả và Oracle |
| Gate 2 | Đọc hiểu mã nguồn và giải thích thuật toán | Đã có tài liệu giải thích chi tiết |
| Gate 3 | Kiểm thử tự động và đánh giá sai số | 160/160 test PASS |

## 3. Kết quả kiểm thử

| Tiêu chí | Kết quả |
|---|---:|
| Số hàm chính | 20 |
| Tổng số test | 160 |
| Test thành công | 160 |
| Test thất bại | 0 |
| Tỷ lệ test thành công | 100% |
| Số nhóm bài tập minh họa | 7 |

## 4. Tổng kết

Chapter 1 được phát triển dựa trên quy trình Vibe Coding gồm 9 bước và 3 cổng chất lượng. Các thuật toán được kiểm chứng bằng Oracle độc lập, kiểm thử trường hợp biên và đánh giá độ ổn định số học.

Toàn bộ 160 trường hợp kiểm thử đã thực hiện đều thành công. Mã nguồn, đặc tả toán học, tài liệu giải thích thuật toán, nhật ký Prompt và kết quả thực nghiệm được lưu trữ nhằm đảm bảo khả năng kiểm chứng, tái lập và tích hợp vào dự án chung của nhóm.
