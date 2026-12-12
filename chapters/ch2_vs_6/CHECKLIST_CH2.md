# Checklist nghiệm thu Chương 2

Căn cứ: `flow/checklist.md`, `flow/RULES.md`, `spec_ch2.md`.

## 1. Definition of Done

- [x] **1. Có spec:** `spec_ch2.md` mô tả công thức, vào/ra kèm `shape`, ký hiệu toán,
  biên bắt buộc và dung sai cho cả 4 bài (2.1–2.4).
- [x] **2. Oracle độc lập:** Đáp án tính tay, bất biến đại số và hàm thư viện chuẩn được
  chốt trong `spec_ch2.md` trước khi viết test; oracle thư viện chỉ nằm trong `test_ch2.py`.
- [x] **3. Không dùng hàm cấm:** `test_no_banned_solver_calls_in_ch2_source` quét AST mọi
  `ch2_*.py`, chặn `np.linalg.*`, `scipy.linalg.*`, `sklearn.*`.
- [x] **4. Không sửa dữ liệu gốc:** Mọi hàm tạo bản sao `np.float64`; test bất biến cho
  RREF, PCA, Gram–Schmidt, Cholesky.
- [x] **5. Chuẩn mực tài liệu mã:** Type hints đầy đủ, docstring nêu công thức và độ phức
  tạp. PEP 8 rà soát thủ công, **chưa chạy linter** (xem mục 4).
- [x] **6. Xử lý biên hợp lệ:** Dùng `tol` (`1e-10`/`1e-12`), không so `== 0` với số thực;
  ném `ValueError` cho shape sai, NaN/inf, cột phụ thuộc, ma trận không đối xứng/không SPD.
- [x] **7. Pass 100% Unit Test:** 31/31 test pass. Mỗi hàm công khai có tối thiểu 2 test
  chuẩn + 2 biên + 1 random seed (xem `TEST_RESULT_ch2.md` mục 3).
- [x] **8. Sai số trong ngưỡng:** So sánh `atol=1e-8…1e-12`, `rtol=1e-6`; các ca ma trận
  nhỏ dùng `atol=1e-10`.
- [ ] **9. Tự giải thích được:** `giai_thich_code_ch2.md` chỉ là tài liệu hỗ trợ; thành
  viên phụ trách phải tự trình bày lại bằng lời. **Chưa xác nhận.**
- [ ] **10. Ghi `PROMPT_LOG.md`:** `PROMPT_LOG_ch2.md` đã có log phiên hiện tại; log các
  phiên trước cần sinh viên bổ sung. **Chưa xác nhận đầy đủ.**
- [ ] **11. Đã commit lên Git:** Chưa commit bộ file này. **Chưa xác nhận.**

## 2. Ba cổng chất lượng

| Cổng | Nội dung | Trạng thái |
|---|---|---|
| Gate 1 | Đọc hiểu bài toán + oracle độc lập | Có tài liệu; chờ sinh viên duyệt |
| Gate 2 | Tự giải thích thuật toán bằng lời | **Chưa xác nhận** – cần sinh viên trình bày |
| Gate 3 | Test đầy đủ + sai số đạt ngưỡng | 31/31 pass, log trong `results_ch2/` |

## 3. Thống kê

| Chỉ tiêu | Giá trị |
|---|---:|
| Bài tập | 4 |
| Hàm/lớp công khai | 9 |
| Test | 31 |
| Pass | 31 |
| Fail | 0 |
| Demo | 4 |

## 4. Việc còn lại

- Chạy linter (ruff/flake8) và CI nếu nhóm yêu cầu.
- Cài `matplotlib` để sinh PNG benchmark.
- Sinh viên tự làm mục 9–11.
