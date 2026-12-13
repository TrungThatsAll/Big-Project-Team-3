# Chương 3 – Giải tích ma trận

| Bài | Nội dung | Loại | Trạng thái |
|---|---|---|---|
| 1 | Gradient và Hessian hàm 3 biến + `numerical_gradient/hessian` | Cơ bản | ✅ spec ✅ code ✅ test ⬜ Trung duyệt |
| 2 | Quy tắc tích và quy tắc chuỗi (quy ước lớp: ∇f là n×m) | Cơ bản | ✅ spec ✅ code ✅ test ⬜ Trung duyệt |
| 3 | Bảng đạo hàm 9 hàm + hình sai số theo δ | Cơ bản | ✅ spec ✅ code ✅ test ⬜ Trung duyệt |
| 4 | Gradient/Hessian hàm mất mát hồi quy ridge | **Ứng dụng ML** | ✅ spec ✅ code ✅ test ⬜ Trung duyệt |
| 5 | Khai triển Taylor bậc 1, 2 | Cơ bản/phân tích | ✅ spec ✅ code ✅ test ⬜ Trung duyệt |

## Đọc theo thứ tự
`spec.md` → `src/ch3calc/` → `tests/` → `giai_thich_code.md` → `analysis.md` → `prompts.md`.

## Chạy
```bash
pytest chapters/ch3_matrix_calculus/tests -v          # 161 test
python chapters/ch3_matrix_calculus/scripts/make_figures.py   # sinh figures/*.png
```

## Chạy độc lập (không cần đổi pytest.ini của nhóm)
Từ thư mục `ch3_matrix_calculus`:
```bash
python -m pip install -r ../../requirements.txt
python -m pytest tests -v
python scripts/make_figures.py
```
Bản kiểm chứng 10/12/2026: 161 test chương pass; 169 pass khi chạy chung pilot của ZIP. Xem `evidence/` và `CHECKLIST_CH3.md`. `mathml.py` chưa có, không tự tạo API giả; cần Trung cung cấp để kiểm tra tương thích.
