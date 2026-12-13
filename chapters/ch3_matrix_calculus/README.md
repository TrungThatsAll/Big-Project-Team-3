# Chương 3 – Giải tích ma trận

## 1. Nội dung và cấu trúc

| Bài | Nội dung |
|---|---|
| 1 | Gradient và Hessian, sai phân tiến/trung tâm |
| 2 | Quy tắc tích và chuỗi; Jacobian theo bố trí n×m của spec |
| 3 | Bảng 9 đạo hàm ma trận, sai số theo δ |
| 4 | Ridge Regression: loss, gradient, Hessian, nghiệm tối ưu |
| 5 | Khai triển Taylor bậc 1 và bậc 2 |

`src/ch3calc/`: mã chính tự cài bằng NumPy cơ bản; `tests/`: Oracle và hồi quy;
`scripts/`: demo và tạo hình; `figures/`: biểu đồ; `evidence/`: kết quả thực chạy.
Đọc `spec.md` → `src/ch3calc/` → `tests/` → `ORACLE_MAP.md` → `analysis.md`.
Nhật ký Vibe Coding: `PROMPT_LOG.md`, `prompts.md`, `FLOW_EXECUTION.md`.

## 2. Môi trường và requirements chung

- Python **3.10+** theo RULES. Khuyến nghị Python **3.13.x**: kiểm thử đợt này trên Python 3.13.5; log Windows cũ dùng 3.13.9. Chưa xác minh toàn bộ trên bản tối thiểu 3.10.
- Cài từ **`requirements.txt` ở gốc repo**, không tạo file requirements trùng riêng cho Chương 3.

| Thư viện | Ngưỡng file chung | Phiên bản kiểm thử | Mục đích |
|---|---|---|---|
| NumPy | >=1.26 | 2.3.5 | Mã chính và Oracle |
| SciPy | >=1.10 | 1.17.0 | Tích hợp `mathml.py` của nhóm |
| SymPy | >=1.12 | 1.14.0 | Oracle trong tests |
| Matplotlib | >=3.8 | 3.10.8 | Tạo biểu đồ |
| pytest | >=8.0 | 9.0.2 | Kiểm thử |
| scikit-learn | >=1.4 | 1.8.0 | Oracle CategoricalNB của Chương 4, không dùng trong Chương 3 |

Các ngưỡng là chính sách dependency (scikit-learn là đề xuất bổ sung); chưa chứng minh mọi tổ hợp ở phiên bản thấp nhất. Phiên bản thực đo lưu trong `evidence/requirements_env_20261213.txt`.

## 3. Chạy từ thư mục gốc repo

```bash
python -m pip install -r requirements.txt
python chapters/ch3_matrix_calculus/scripts/run_examples_ch3.py
python chapters/ch3_matrix_calculus/scripts/make_figures.py
python -m pytest chapters/ch3_matrix_calculus/tests -v
```

Chạy riêng từ thư mục `chapters/ch3_matrix_calculus` trong repo: `python -m pytest tests -v`.
Các test tích hợp dùng `mathml.py` gốc và API Chương 1; không sao chép code các chương khác.

## 4. Kiểm thử và nghiệm thu

Snapshot nhóm 13/12/2026: **299 test Chương 3 pass; 542 test khi loại Ch4 và pilot khỏi lệnh chạy gốc; Ch4 chạy riêng 31 pass, pilot nạp đúng module riêng 7 pass.** File Ch5 đính kèm chạy riêng 20 pass (không cộng thêm vào tổng vì đã có test Ch5 trong repo). Lệnh pytest gốc đầy đủ còn 5 lỗi thu thập của Ch4/pilot; xem `TEST_RESULT.md`. Không tuyên bố toàn repo chạy sạch.

Đã đối chiếu Flow và `mathml.py`. Không thay thế việc sinh viên tự giải thích, xác nhận dung sai và các cổng nghiệm thu với Trung. Bản cập nhật chỉ sửa tài liệu, demo và dependency chung; không đổi thuật toán 5 bài.
