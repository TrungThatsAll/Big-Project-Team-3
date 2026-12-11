# Checklist nghiệm thu Chapter 1 – 11 tiêu chí của nhóm

Nguồn: `flow/checklist.md` và `flow/RULES.md` do nhóm cung cấp; đối chiếu đề Chương 1 và Phần B của giảng viên. Ký hiệu [x] là có bằng chứng kỹ thuật trong bản cục bộ, [ ] là chưa được xác nhận đầy đủ. Không dùng checklist này để tự nhận đã vượt Gate 2.

- [x] **1. Spec:** `spec.md` có công thức, input/output, shape, dung sai, trường hợp biên và bài tập.
- [ ] **2. Oracle trước code:** Có Oracle độc lập trong `spec.md` và `tests/`; log regression trước sửa chứng minh trình tự ở vòng sửa lỗi. Chưa có bằng chứng đầy đủ về trình tự trước khi sinh mã bản đầu. Sinh viên cần duyệt.
- [x] **3. Không dùng hàm cấm:** `tests/test_numerical.py` có kiểm tra AST source; `np.linalg`/`@` dùng để đối chiếu, không thay thuật toán trong `src/`.
- [x] **4. Không sửa dữ liệu gốc:** `_matrix` và hàm giải hệ/hồi quy tạo bản sao; test Oracle so snapshot trước/sau trên các đầu vào ndarray đã thử. Ngoại lệ kiểu complex128 cần thiết cho Hermitian/chuyển vị liên hợp.
- [ ] **5. Chuẩn tài liệu mã:** Có type hints, docstring NumPy và độ phức tạp; `giai_thich_code.md` bổ sung diễn giải. Chưa xác nhận toàn bộ PEP 8 bằng linter; người phụ trách cần rà soát.
- [x] **6. Biên và dung sai:** Có kiểm tra shape, pivot, suy biến, NaN/Inf, tol; regression scale. Phép so scale/định thức với 0 trong source là kiểm tra zero biểu diễn, không thay cho ngưỡng pivot. Gần suy biến có giới hạn số học, đã ghi README.
- [x] **7. Test:** 160 test pass tại môi trường cục bộ; 100 ca được phân bổ 5 ca/20 hàm công khai, thêm các ca khác. Không coi số lượng test là bằng chứng đúng tuyệt đối.
- [x] **8. Sai số:** Oracle so atol=1e−8, rtol=1e−6 (hoặc dung sai phù hợp với đại lượng nhỏ, ví dụ det dùng atol=0); điều kiện quá kém có thể bị từ chối theo spec.
- [ ] **9. Tự giải thích:** Có tài liệu hướng dẫn nhưng cần chính sinh viên giải thích bằng lời của mình và tự chạy các bài tập kiểm tra ở cuối `giai_thich_code.md`.
- [ ] **10. Prompt log:** `PROMPT_LOG.md` có các prompt thực tế của cuộc trò chuyện, lỗi AI trước đó và bằng chứng test. Cần bổ sung log phiên sinh mã đầu nếu có, phản tư cá nhân và bản chụp/xuất chat nếu yêu cầu.
- [ ] **11. Git:** Bản V2 cục bộ chưa commit. Bản đầu đã được đưa lên GitHub theo ảnh người dùng cung cấp. Nếu chỉ commit một lần, chưa đáp ứng đầy đủ yêu cầu commit từng bước nhỏ. Không sửa lịch sử để tạo minh chứng giả.

## Cổng chất lượng

| Cổng | Bằng chứng | Trạng thái |
|---|---|---|
| Gate 1 | Spec, Oracle, regression trước sửa | Cần người phụ trách duyệt và xác nhận trình tự |
| Gate 2 | Giải thích code và bài tự kiểm tra | Chưa xác nhận |
| Gate 3 | 160 test, báo cáo sai số, log kết quả | Đạt trên bộ test cục bộ |

## Xác nhận cá nhân (tự điền sau khi thực hiện)
- Họ tên: …
- Ngày chạy lại: …
- Kết quả chạy test trên máy cá nhân: …
- Phần tự giải thích được / chưa được: …
- Commit ID bản nộp: …
- Tỷ lệ tham gia: do nhóm thống nhất.
