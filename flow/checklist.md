# Checklist Nghiệm Thu "Definition of Done" (Mục A4)

Một hàm hoặc bài tập chỉ được coi là **HOÀN THÀNH** khi thành viên phụ trách tick đủ 11 tiêu chí sau:

- [ ] **1. Có `spec.md`:** Đã xác định rõ công thức, đầu vào/đầu ra kèm `shape`, ký hiệu toán học và các trường hợp biên.
- [ ] **2. Có Oracle độc lập:** Đã chốt sẵn đáp án tính tay, tính chất toán học hoặc hàm thư viện chuẩn (`numpy`/`scipy`/`sympy`) **trước** khi sinh mã.
- [ ] **3. Không dùng hàm cấm:** Đã rà soát mã nguồn và `import`, xác nhận không gọi các hàm giải sẵn bị cấm trong `RULES.md`.
- [ ] **4. Không sửa dữ liệu gốc:** Hàm làm việc trên bản sao `np.float64`, không làm biến đổi trực tiếp (`mutate`) mảng đầu vào.
- [ ] **5. Chuẩn mực tài liệu mã:** Có Type Hints đầy đủ, Docstring chuẩn (nêu công thức toán + độ phức tạp), tuân thủ PEP 8.
- [ ] **6. Xử lý biên hợp lệ:** Không dùng `== 0` với số thực (dùng dung sai `tol = 1e-12`), ném `ValueError` rõ ràng khi đầu vào sai hoặc ma trận suy biến.
- [ ] **7. Pass 100% Unit Test (`pytest`):** Có tối thiểu 2 test chuẩn, 2 test biên và 1 test ngẫu nhiên (cố định seed) đối chiếu Oracle.
- [ ] **8. Sai số trong ngưỡng:** Sai số so với Oracle nằm trong giới hạn cho phép (`atol=1e-8` hoặc `rtol=1e-6`).
- [ ] **9. Tự giải thích được:** Thành viên phụ trách nắm rõ từng dòng mã và tự giải thích lại được bản chất toán học **bằng lời của mình**.
- [ ] **10. Ghi `PROMPT_LOG.md`:** Đã lưu prompt đã dùng, lỗi AI gặp phải (nếu có) và nguyên nhân/cách khắc phục.
- [ ] **11. Đã commit lên Git:** Mã nguồn và test đã được commit theo bước nhỏ với thông điệp (`commit message`) rõ ràng.