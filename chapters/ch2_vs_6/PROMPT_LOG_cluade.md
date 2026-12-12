# PROMPT_LOG.md – Nhật ký Prompt (Chương 2 & Chương 6)

Theo mục 7 của Checklist "Definition of Done": lưu đầy đủ lịch sử prompt, kể cả prompt lỗi và cách sửa.

- **Nguồn đặc tả:** `giải bài tập tự chọn chương 2 và chương 6.md`
- **Cấu trúc đầu ra:** `src/` (mã nguồn) và `tests/` (kiểm thử), theo `RULES.md`

---

## Prompt #1 – Yêu cầu ban đầu

**Người dùng:**
> từ file md này tạo chương trình cho tôi

**Mẫu áp dụng:** Không dùng mẫu chuẩn (Tình huống 1) – prompt chưa có đặc tả đầu vào/đầu ra, ràng buộc, test case.

**Kết quả AI:** Hiểu "chương trình" là ứng dụng web (dashboard tương tác).

**Đánh giá:** ❌ **Prompt lỗi (mơ hồ).** Từ "chương trình" không nói rõ dạng sản phẩm (web, script, thư viện) và AI tự suy diễn.

**Bài học:** Nêu rõ dạng đầu ra (file `.py`, cấu trúc thư mục) ngay từ đầu.

---

## Prompt #2 – Sửa hướng

**Người dùng:**
> tạo trc code cho tôi xem tôi ko cần wep

**Kết quả AI:** Bỏ hướng web, hỏi lại cách tổ chức code (1 file / mỗi bài 1 file / tách `src/` + `tests/`).

**Đánh giá:** ✅ Đã sửa đúng hướng sau khi làm rõ.

---

## Prompt #3 – Chọn cấu trúc

**Người dùng:** Chọn *"Tách src/ và tests/ riêng biệt như RULES.md yêu cầu"*.

**Kết quả AI:** Tạo 4 file trong `mlmath/src/`:

| File | Nội dung | Bài |
| :--- | :--- | :--- |
| `ch2_polynomial_derivative.py` | `rref_and_pivots`, `inverse_matrix`, `analyze_polynomial_derivative` | 2.1 |
| `ch2_pca.py` | `CustomPCA` | 2.2 |
| `ch6_confidence_interval.py` | `sample_mean_and_unbiased_var`, `confidence_interval_mean`, `simulate_ci_coverage` | 6.1 |
| `ch6_mle_map.py` | `GaussianGenerativeClassifier`, `MAPRidgeRegression` | 6.2 |

**Thay đổi so với mã trong file đặc tả (cần người phụ trách rà soát ở Quality Gate 2):**
1. `MAPRidgeRegression.fit` giải hệ bằng `rref_and_pivots` (import từ `ch2_polynomial_derivative`) thay vì vòng lặp khử Gauss viết lại, để tái dùng mã Chương 2.
2. `inverse_matrix`: điều kiện kiểm tra suy biến đơn giản hóa còn `len(pivots) < n`.
3. Bổ sung docstring chi tiết và khối demo `if __name__ == "__main__"` cho mỗi file.
4. `ch6_mle_map.py` import theo kiểu `from ch2_polynomial_derivative import ...`, nên cần chạy từ thư mục `src/` hoặc cấu hình `PYTHONPATH`.

**Đánh giá:** ⚠️ **Chưa xác minh.** Mã chưa được chạy và chưa có `pytest`.

---

## Prompt #4 – Tạo nhật ký

**Người dùng:**
> tạo file promt_log.md

**Kết quả AI:** Tạo file này.

---

## Trạng thái Checklist Definition of Done

| # | Mục | Trạng thái |
| :--- | :--- | :--- |
| 1 | Đặc tả `spec.md` | ⬜ Chưa tách thành file riêng (đặc tả nằm trong file `.md` nguồn) |
| 2 | Quy tắc thư viện | ⬜ Chưa rà soát (xem lưu ý bên dưới) |
| 3 | Chất lượng mã | ✅ Có type hints, docstring, kiểm tra `ndim`/`shape` |
| 4 | Hiểu mã (QG2) | ⬜ Người phụ trách chưa đọc và ghi chú |
| 5 | `pytest` | ⬜ Chưa tạo thư mục `tests/` |
| 6 | Đối chiếu Oracle | ⬜ Chưa chạy |
| 7 | Lưu vết Prompt & Git | 🟡 Đã có log này, chưa commit |

### Lưu ý cần rà soát ở Quality Gate 2
- Mã dùng toán tử `@` và `np.linalg.pinv`. `RULES.md` chỉ cấm `@` cho phép toán ma trận cơ bản ở Chương 1 và liệt kê rõ danh sách hàm `np.linalg` bị cấm (không có `pinv`), nhưng nên xác nhận lại với giảng viên.
- `CustomPCA` dùng `np.linalg.eigh`: được phép theo đặc tả Bài 2.2.
- Bài 2.2 và 6.2 dùng `sklearn` làm Oracle, chỉ được đặt trong `tests/`.

---

## Việc tiếp theo
1. Tạo `tests/` với 4 file test (Oracle tính tay + đối chiếu NumPy/sklearn + tối thiểu 2 trường hợp biên mỗi hàm).
2. Chạy `pytest`, ghi lại kết quả PASS/FAIL vào log này (kể cả lỗi và cách sửa).
3. Commit Git, ví dụ: `feat(ch2,ch6): implement ch2 and ch6 exercises following vibe coding flow`.
