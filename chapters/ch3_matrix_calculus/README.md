# Chương 3 – Giải tích ma trận

Bản cập nhật đối chiếu với `Big-Project-Team-3-main.zip` người dùng cung cấp ngày 13/12/2026 (không phải truy cập trực tiếp GitHub). Giữ nguyên 5 bài và API công khai đã nộp.

| Bài | Nội dung |
|---|---|
| 1 | Gradient, Hessian và sai phân số |
| 2 | Quy tắc chuỗi, tích; quy ước đạo hàm n×m |
| 3 | Bảng 9 đạo hàm và khảo sát sai số delta |
| 4 | Ridge regression: loss, gradient, Hessian, nghiệm |
| 5 | Taylor bậc 1, 2 và bậc hội tụ |

## Chạy từ thư mục gốc repo nhóm

Cần Python 3.10+, NumPy, SymPy, Matplotlib, pytest; SciPy cần cho `mathml.py` và test tích hợp, không dùng trong src Chương 3.

```bash
python -m pip install -r chapters/ch3_matrix_calculus/requirements-ch3.txt
python -m pytest chapters/ch3_matrix_calculus/tests -q
python -m pytest -q --ignore=flow/pivot/tests
python chapters/ch3_matrix_calculus/scripts/make_figures.py
```

Trên snapshot nhóm sau cập nhật: **299 test Chương 3 đạt, 479 test toàn repo khi loại riêng pilot**. Chạy `python -m pytest -q` không loại pilot còn lỗi import `matrix_multiply` từ `mathml.py` gốc; xem `FLOW_EXECUTION.md`. Không coi lệnh loại pilot là kết quả pass toàn bộ. Pilot chạy riêng với đúng `mathml_pivot.py`: 7 pass.

## Chạy độc lập trong thư mục chương

```bash
python -m pip install -r requirements-ch3.txt
python -m pytest tests -q
python scripts/make_figures.py
```

Nếu không có `mathml.py` của nhóm, module test tích hợp được skip rõ lý do; không tính skip thành pass. Các test kỹ thuật còn lại phải đạt. Dùng `spec.md`, `ORACLE_MAP.md`, `FLOW_EXECUTION.md`, `PROMPT_LOG.md`, `CHECKLIST_CH3.md`, `analysis.md` và `giai_thich_code.md` để kiểm tra và học. `prompts.md` giữ lịch sử cũ và tham chiếu nhật ký mới. Không bịa prompt hoặc xác nhận hộ sinh viên bước tự giải thích.

## Trạng thái

Đã đọc Flow và mathml.py trong ZIP nhóm, giữ nguyên mathml.py, flow/ và các chương khác. Đã kiểm thử tương thích với các API thực tế Chương 1 và 5. Chưa xác nhận đề gốc/duyệt của Trung, Cổng 2 của sinh viên, toàn bộ repo pass trong một lệnh, hay trạng thái GitHub sau cập nhật. Cần Trung xử lý/xác nhận pilot và sinh viên tự giải thích trước khi chốt nghiệm thu.
