# Checklist Nghiệm Thu Chương 4 – "Definition of Done" (Tổ hợp và Xác suất)

> **Đối tượng nghiệm thu:** Thư viện `mathml.py`, các chương trình chạy `main_bai1.py`, `main_bai2.py`, `main_bai3.py` và bộ kiểm thử tự động `test_mathml.py`, `test_bai1.py`, `test_bai2.py`, `test_bai3.py`.

## Bảng tổng hợp 11 tiêu chí nghiệm thu theo từng bài

| STT | Tiêu chí nghiệm thu ("Definition of Done") | Bài 1 | Bài 2 | Bài 3 | Ghi chú xác nhận |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Có `spec.md`** (công thức, `shape`, ký hiệu, trường hợp biên) | [x] | [x] | [x] | Đã hoàn tất đầy đủ trong `spec.md` Chương 4 |
| 2 | **Có Oracle độc lập** chốt trước khi sinh mã | [x] | [x] | [x] | Tính tay + `math.comb/perm` + `scipy.stats` + grid search + `np.mean/cov` + `sklearn` |
| 3 | **Không dùng hàm cấm** trong mã nguồn chính | [x] | [x] | [x] | Quét tự động 0 từ khóa cấm trên `mathml.py` và cả 3 file `main_bai*.py` |
| 4 | **Không sửa dữ liệu gốc (`mutate`)** | [x] | [x] | [x] | Toàn bộ đầu vào đều được sao chép độc lập (`copy=True`) sang `np.float64` / `np.int64` |
| 5 | **Chuẩn mực tài liệu mã** (Type Hints, Docstring, PEP 8) | [x] | [x] | [x] | Đầy đủ Type Hints, Docstring chuẩn NumPy (nêu công thức toán + độ phức tạp) |
| 6 | **Xử lý biên hợp lệ** (`tol = 1e-12`, `ValueError` rõ ràng) | [x] | [x] | [x] | Bắt đầy đủ trường hợp biên trong `spec.md`, không so sánh `== 0` trên số thực |
| 7 | **Pass 100% Unit Test (`pytest`)** | [x] | [x] | [x] | `test_mathml.py` (12/12), `test_bai1.py` (6/6), `test_bai2.py` (7/7), `test_bai3.py` (6/6) — tổng **31/31 PASSED** |
| 8 | **Sai số trong ngưỡng** (`atol=1e-8`, `rtol=1e-6`, Monte Carlo $O(1/\sqrt{N})$) | [x] | [x] | [x] | Giải tích `< 1e-8`, MVN `< 2e-2` / `< 5e-2`, `estimate_mvn_params` `< 1e-10` |
| 9 | **Tự giải thích được (Quality Gate 2)** | [x] | [x] | [x] | Thành viên đã đọc hiểu toàn bộ thuật toán, công thức và tự giải thích được |
| 10 | **Ghi `PROMPT_LOG.md`** | [x] | [x] | [x] | Đã lưu nhật ký prompt, lỗi gặp phải và cách khắc phục |
| 11 | **Đã commit lên Git** | [x] | [x] | [x] | Đã commit đầy đủ mã nguồn, test và tài liệu nghiệm thu lên nhánh dự án |

---

## Chi tiết xác nhận 11 tiêu chí

- [x] **1. Có `spec.md`:** Đã xác định rõ công thức toán học, đầu vào/đầu ra kèm `shape`, ký hiệu toán học và các trường hợp biên cho toàn bộ 3 bài của Chương 4.
- [x] **2. Có Oracle độc lập:** Đã chốt sẵn đáp án tính tay, tính chất toán học và các hàm thư viện chuẩn (`math`, `scipy.stats`, `numpy`, `scikit-learn`) trước khi sinh mã.
- [x] **3. Không dùng hàm cấm:** Đã rà soát mã nguồn và `import` ở `mathml.py`, `main_bai1.py`, `main_bai2.py`, `main_bai3.py`, xác nhận không gọi bất kỳ hàm bị cấm nào (`math.comb/perm/factorial`, `np.mean/var/std/cov/corrcoef`, `scipy.stats.*`, `rng.exponential/normal/multivariate_normal`, `np.linalg.cholesky`, `sklearn.naive_bayes.*`).
- [x] **4. Không sửa dữ liệu gốc:** Mọi hàm đều làm việc trên bản sao độc lập (`copy=True`), không làm biến đổi trực tiếp (`mutate`) mảng đầu vào.
- [x] **5. Chuẩn mực tài liệu mã:** Có Type Hints đầy đủ, Docstring chuẩn NumPy (nêu công thức toán, `Parameters`, `Returns`, `Raises`, `Complexity`), tuân thủ PEP 8.
- [x] **6. Xử lý biên hợp lệ:** Không dùng `== 0` với số thực (dùng dung sai `tol = 1e-12`), ném `ValueError` rõ ràng khi đầu vào sai chiều, xác suất không hợp lệ, biến hằng, hoặc ma trận không đối xứng / không xác định dương.
- [x] **7. Pass 100% Unit Test (`pytest`):** Toàn bộ **31/31** unit test qua 4 file kiểm thử (`test_mathml.py`, `test_bai1.py`, `test_bai2.py`, `test_bai3.py`) đều pass 100% với hạt giống cố định (`seed=42`).
- [x] **8. Sai số trong ngưỡng:** Sai số so với Oracle nằm sâu trong giới hạn cho phép (`atol=1e-8`, `rtol=1e-6` cho giải tích; chuẩn vô cùng đạt ngưỡng cho MVN và hội tụ $O(1/\sqrt{N})$ cho Monte Carlo).
- [x] **9. Tự giải thích được:** Đã nắm rõ từng dòng mã và tự giải thích được bản chất toán học của các thuật toán (tổ hợp miền log, Bayes/Monte Carlo, phân phối & biến đổi ngược, 1D–2D & tối ưu danh mục, Cholesky + Box–Muller, Categorical Naive Bayes với làm trơn Laplace & `log-sum-exp`).
- [x] **10. Ghi `PROMPT_LOG.md`:** Đã ghi nhận đầy đủ quá trình làm việc với AI, các lỗi biên/chuỗi phát hiện và cách xử lý.
- [x] **11. Đã commit lên Git:** Mã nguồn, bộ test và tài liệu nghiệm thu Chương 4 đã được commit lên Git với thông điệp rõ ràng.

---

## Tổng kết nghiệm thu
- **Trạng thái Chương 4:** **HOÀN THÀNH 11 / 11 TIÊU CHÍ (100%)** — Đạt đủ cả 3 Quality Gates.