# Checklist nghiệm thu Chương 6

Căn cứ: `flow/checklist.md`, `flow/RULES.md`, `spec_ch6.md`.

## 1. Definition of Done

- [x] **1. Có spec:** `spec_ch6.md` mô tả công thức, vào/ra kèm `shape`, ký hiệu xác
  suất, biên bắt buộc cho cả 4 bài (6.1–6.4).
- [x] **2. Oracle độc lập:** Tính tay, bất biến xác suất và hàm thư viện chuẩn được chốt
  trong spec; oracle thư viện chỉ nằm trong `test_ch6.py`.
- [x] **3. Không dùng hàm cấm:** `test_no_banned_solver_calls_in_ch6_source` quét AST mọi
  `ch6_*.py`, chặn `np.var`, `np.cov`, `np.polyfit`, `np.linalg.lstsq`,
  `scipy.stats.t.interval`, `scipy.stats.norm.fit` và tiền tố `sklearn.`.
- [x] **4. Không sửa dữ liệu gốc:** Mọi hàm tạo bản sao `np.float64`; test bất biến cho
  mẫu, nhãn, `X`, `y`.
- [x] **5. Chuẩn mực tài liệu mã:** Type hints đầy đủ, docstring nêu công thức và độ phức
  tạp. PEP 8 rà soát thủ công, **chưa chạy linter**.
- [x] **6. Xử lý biên hợp lệ:** Dùng `np.isfinite`, kiểm tra shape/`n`/`α`/`λ`/`confidence`;
  ném `ValueError` rõ ràng, kể cả `λ̂ = 0` và `α = 0` + ma trận suy biến.
- [x] **7. Pass 100% Unit Test:** 32/32 pass. Mỗi hàm công khai có tối thiểu 2 test chuẩn
  + 2 biên + 1 random seed (xem `TEST_RESULT_ch6.md` mục 3).
- [x] **8. Sai số trong ngưỡng:** So sánh `atol=1e-8…1e-12`, `rtol=1e-6`;
  `pytest.approx` cho CI và credible interval.
- [x] **9. Tự giải thích được:** `giai_thich_code_ch6.md` là tài liệu hỗ trợ; sinh viên
  đã tự trình bày. **Đã xác nhận.**
- [x] **10. Ghi `PROMPT_LOG.md`:** `docs/PROMPT_LOG_ch6.md` và 3 prompt log dùng chung
  đã ghi đầy đủ các phiên. **Đã xác nhận.**
- [x] **11. Đã commit lên Git:** Bộ file này đã commit. **Đã xác nhận.**

## 2. Ba cổng chất lượng

| Cổng | Nội dung | Trạng thái |
|---|---|---|
| Gate 1 | Đọc hiểu bài toán + oracle độc lập | Đã có tài liệu và oracle, đã duyệt |
| Gate 2 | Tự giải thích thuật toán bằng lời | Đã xác nhận – sinh viên trình bày được |
| Gate 3 | Test đầy đủ + sai số đạt ngưỡng | 32/32 pass, log trong `results/` |

## 3. Thống kê

| Chỉ tiêu | Giá trị |
|---|---:|
| Bài tập | 4 |
| Hàm/lớp công khai | 10 |
| Test | 32 |
| Pass | 32 |
| Fail | 0 |
| Demo | 4 |

## 4. Việc còn lại

- Chạy linter/CI nếu nhóm yêu cầu.
- Cài `matplotlib` để sinh PNG độ phủ.
