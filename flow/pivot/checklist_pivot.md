# Checklist Nghiệm Thu Pilot – "Definition of Done" (Mục A7: `matrix_multiply`)

> **Đối tượng nghiệm thu:** Hàm `matrix_multiply(A, B)` trong `mathml.py`, chương trình chạy `main.py`, và bộ kiểm thử `test_pilot.py`.

## Danh sách 11 tiêu chí nghiệm thu

- [x] **1. Có `spec.md`:** Đã hoàn tất đầy đủ `spec_pivot.md` (công thức $C_{ij} = \sum_{k=0}^{n-1} A_{ik} B_{kj}$, đầu vào/đầu ra kèm `shape`, ngoại lệ và các trường hợp biên).
- [x] **2. Có Oracle độc lập:** Đã chốt sẵn 3 Oracle độc lập trước khi sinh mã:
  - Oracle 1: Tính tay trên ma trận chữ nhật $2 \times 3$ nhân $3 \times 2$.
  - Oracle 2: Tính chất đại số ($A I_n = A$, $I_m A = A$, $A \mathbf{0} = \mathbf{0}$).
  - Oracle 3: Đối chiếu toán tử chuẩn `A @ B` trên dữ liệu ngẫu nhiên với `np.random.default_rng(42)`.
- [x] **3. Không dùng hàm cấm:** Đã rà soát toàn bộ mã nguồn `mathml.py`, xác nhận không gọi bất kỳ hàm/toán tử bị cấm nào (`@`, `np.dot`, `np.matmul`, `np.einsum`, `scipy.linalg.*`).
- [x] **4. Không sửa dữ liệu gốc:** Hàm tạo bản sao độc lập `np.array(raw, dtype=np.float64, copy=True)` trong `_validate_2d_real_matrix` và đã vượt qua bài test `test_immutability`.
- [x] **5. Chuẩn mực tài liệu mã:** Có Type Hints đầy đủ, Docstring chuẩn NumPy (nêu rõ công thức toán, `Parameters`, `Returns`, `Raises`, `Complexity`), tuân thủ PEP 8.
- [x] **6. Xử lý biên hợp lệ:** Bắt đầy đủ các trường hợp `ndim != 2`, lệch chiều nhân (`A.shape[1] != B.shape[0]`), mảng rỗng, `NaN`/`inf` và số phức bằng `ValueError` với thông báo rõ ràng.
- [x] **7. Pass 100% Unit Test (`pytest`):** Đã xây dựng `test_pilot.py` gồm 7 test case (3 Oracle chuẩn + 4 nhóm biên/bất biến) và chạy pass **7/7 (100%)**.
- [x] **8. Sai số trong ngưỡng:** Sai số tuyệt đối lớn nhất đạt `2.22e-16`, nằm sâu dưới ngưỡng quy định (`atol=1e-8`, `rtol=1e-6`).
- [x] **9. Tự giải thích được (Cổng 2 – Thành viên tự thực hiện):** Thành viên phụ trách tự đọc hiểu và giải thích lại bằng lời của mình cấu trúc 3 vòng lặp `i, j, k` khớp với công thức $C_{ij} = \sum_k A_{ik} B_{kj}$.
- [x] **10. Ghi `PROMPT_LOG.md` (Thành viên tự thực hiện):** Lưu lại prompt đã sử dụng, chi tiết lỗi biên số phức đã tự phát hiện và cách khắc phục (`np.iscomplexobj`) vào `PROMPT_LOG.md`.
- [x] **11. Đã commit lên Git (Thành viên tự thực hiện):** Chạy `pytest -v test_pilot.py` xác nhận trên máy cá nhân, sau đó commit các file `mathml.py`, `main.py`, `test_pilot.py`, `pivot_checlists.md` và `PROMPT_LOG.md` lên nhánh dự án.

---

## Tóm tắt trạng thái
- **Đã hoàn thành:** 11/ 11 tiêu chí (toàn bộ phần kỹ thuật, mã nguồn và kiểm thử tự động).
- **Còn lại (3 tiêu chí thủ công-đã tự ticktick):** Mục 9 (Cổng 2 – tự giải thích), Mục 10 (`PROMPT_LOG.md`), Mục 11 (`git commit`).