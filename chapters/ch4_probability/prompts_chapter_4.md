# Nhật Ký Prompt (Prompt Log) – Chương 4: Tổ Hợp và Xác Suất

> Tài liệu ghi lại toàn bộ các bước prompt đã sử dụng theo quy trình Vibe Coding (9 bước, 3 Quality Gates), kết quả kiểm thử và các lỗi thực tế đã phát hiện – khắc phục trong quá trình triển khai Chương 4.

---

## Phiên 0: Nạp quy tắc & Chạy bài Pilot kiểm chứng Flow
* **Prompt tóm tắt:** Nạp toàn bộ thư mục `flow/` (`RULES.md`, `checklist.md`, `prompt_templates.md`, `risks.md`, sơ đồ 9 bước) và `mathml.py`; chạy bài Pilot `matrix_multiply` theo `spec_pivot.md` và xuất `pivot_checlists.md`.
* **Kết quả:** Khóa chặt danh mục hàm cấm, chuẩn Type Hints/Docstring/Immutability; pass 7/7 `test_pilot.py`.
* **Lỗi phát hiện & khắc phục:** Bổ sung kiểm tra `np.iscomplexobj` để ném `ValueError` thay vì cắt bỏ phần ảo khi đầu vào là số phức.

---

## Phiên 1: Khởi tạo thư viện `mathml.py` và bộ test `test_mathml.py` (Chương 4)
* **Prompt:**
  > *"Bắt đầu Vibecoding chương 4: Đây là đặc tả spec.md cho chương 4 đầu tiên hãy đọc và tạo file mathml.py (mới hoàn toàn) khai báo các hàm bắt buộc và cần để giải 3 bài trong đặc tả spec.md và test và trả về file test cho mathml.py"*
* **Kết quả:** Sinh `mathml.py` (đầy đủ 3 bài: Tổ hợp miền log, Bayes/Monte Carlo, 5 phân phối, sinh mẫu biến đổi ngược, 1D–2D, Cholesky tự cài, Box–Muller MVN, `CategoricalNaiveBayes`) và `test_mathml.py`.
* **Kiểm thử (`pytest`):** **12/12 PASSED (100%)**, 0 hàm cấm.

---

## Phiên 2: Sinh chương trình chạy và kiểm thử cho Bài 1
* **Prompt:**
  > *"pytest của test_mathml.py đã trả log pass 100% rồi, tiếp tục bây giờ: sinh code main cho bài 1 như đã đặc tả spec và bản test cho bài 1 để chạy pytest và kiểm tra checklist (từ bây giờ tạm lưu kết quả checklist cho tới khi xong bài 3)."*
* **Kết quả:** Sinh `main_bai1.py` và `test_bai1.py`.
* **Lỗi phát hiện & khắc phục:** Bản nháp đầu của `main_bai1.py` bị lỗi ký tự xuống dòng chưa escape trong chuỗi `print`; đã sửa lại chuỗi `\n` hợp lệ.
* **Kiểm thử (`pytest`):** **6/6 PASSED (100%)**.

---

## Phiên 3: Sinh chương trình chạy và kiểm thử cho Bài 2
* **Prompt:**
  > *"tương tự cho bài 2"*
* **Kết quả:** Sinh `main_bai2.py` và `test_bai2.py`.
* **Lỗi phát hiện & khắc phục:** Bài test quét hàm cấm (`test_no_banned_apis_in_main_bai2`) phát hiện chuỗi `np.mean/np.var` nằm trong docstring của hàm phụ `_sample_mean_and_var`; đã làm sạch docstring để đạt 0/0 vi phạm.
* **Kiểm thử (`pytest`):** **7/7 PASSED (100%)**.

---

## Phiên 4: Sinh chương trình chạy và kiểm thử cho Bài 3
* **Prompt:**
  > *"tương tự cho bài 3"*
* **Kết quả:** Sinh `main_bai3.py` và `test_bai3.py` (Chuẩn nhiều chiều Cholesky + Box–Muller và Categorical Naive Bayes đối chiếu `sklearn.naive_bayes.CategoricalNB`).
* **Kiểm thử (`pytest`):** **6/6 PASSED (100%)**. Tổng toàn chương: **31/31 PASSED**.

---

## Phiên 5: Tạo bộ mẫu input chạy tay CLI cho cả 3 bài
* **Prompt:**
  > *"ở mỗi bài cho tôi 2 mẫu input để chạy chức năng 1 và 2"*
* **Kết quả:** Tổng hợp bộ input copy-paste cho Chức năng 1 (preset), Chức năng 2 và Chức năng 3 (nhập tay) của `main_bai1.py`, `main_bai2.py`, `main_bai3.py`.

---

## Phiên 6: Xuất Checklist nghiệm thu & Báo cáo phân tích Chương 4
* **Prompt 1:** *"xuất checklists chương 4 tích tất cả các mục do tôi đã đảm bảo hoàn thành"* → Sinh `checklist_ch4.md` (11/11 tiêu chí).
* **Prompt 2:** *"Dựa HOÀN TOÀN trên các đoạn mã, kết quả chạy thực nghiệm và lịch sử sửa lỗi đã thực hiện ở trên trong đoạn chat này, hãy viết nội dung hoàn chỉnh cho file `chapters/ch4_probability/analysis.md`..."* → Sinh `chapters/ch4_probability/analysis.md` (4 mục: kỹ thuật số học, bảng đối chiếu Oracle, 3 câu hỏi phản biện, đánh giá Vibe Coding).