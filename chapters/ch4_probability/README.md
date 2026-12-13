# Chương 4: Tổ Hợp và Xác Suất (`mlmath`)

Thư mục này chứa toàn bộ mã nguồn tự cài đặt, chương trình chạy thực nghiệm, bộ kiểm thử tự động (`pytest`) và tài liệu nghiệm thu cho **Chương 4: Tổ hợp và Xác suất**, tuân thủ nghiêm ngặt quy trình Vibe Coding (9 bước, 3 Quality Gates) và `RULES.md`.

---

## 1. Cấu trúc tệp tin

```text
chapters/ch4_probability/
├── spec.md              # Đặc tả toán học, shape, biên và Oracle (Quality Gate 1)
├── mathml.py            # Thư viện tự cài đặt toàn bộ hàm/lớp cho Bài 1, 2, 3
├── main_bai1.py         # Chương trình chạy Bài 1: Tổ hợp, Nhị thức, Bayes & Monte Carlo
├── main_bai2.py         # Chương trình chạy Bài 2: 5 Phân phối, Sinh mẫu, BĐT & Vector 1D-2D
├── main_bai3.py         # Chương trình chạy Bài 3: Chuẩn nhiều chiều (Cholesky) & Naive Bayes
├── test_mathml.py       # Unit tests cho thư viện mathml.py (12 tests)
├── test_bai1.py         # Unit tests cho Bài 1 (6 tests)
├── test_bai2.py         # Unit tests cho Bài 2 (7 tests)
├── test_bai3.py         # Unit tests cho Bài 3 (6 tests)
├── checklist_ch4.md     # Checklist nghiệm thu "Definition of Done" (11/11 tiêu chí)
├── analysis.md          # Báo cáo phân tích toán học, Oracle & 3 câu hỏi phản biện
├── promts.md            # Nhật ký prompt và lịch sử sửa lỗi
└── README.md            # Tài liệu hướng dẫn sử dụng chương
```

---

## 2. Yêu cầu môi trường

* **Python:** `3.10+`
* **Thư viện nền (mã nguồn chính):** `numpy`
* **Thư viện kiểm thử & Oracle (chỉ dùng trong `test_*.py`):** `pytest`, `scipy`, `scikit-learn`

Cài đặt nhanh:
```bash
pip install numpy pytest scipy scikit-learn
```

---

## 3. Hướng dẫn chạy chương trình

Mỗi file `main_bai*.py` đều có menu terminal gồm **Chức năng 1** (chạy toàn bộ đề mẫu & đề tự đặt theo `spec.md`) và **Chức năng 2, 3** (tự nhập dữ liệu từ bàn phím):

```bash
python main_bai1.py
python main_bai2.py
python main_bai3.py
```

---

## 4. Hướng dẫn chạy kiểm thử (`pytest` – Quality Gate 3)

Chạy toàn bộ **31 unit tests** đối chiếu Oracle độc lập (`math.comb/perm`, `scipy.stats`, `np.mean/cov`, `sklearn.naive_bayes.CategoricalNB`, grid search 10.000 điểm) và kiểm tra tự động danh mục hàm cấm:

```bash
pytest -v test_mathml.py test_bai1.py test_bai2.py test_bai3.py
```

**Kết quả nghiệm thu:** `31 passed (100%)` với hạt giống cố định `seed = 42`, sai số giải tích đạt `atol = 1e-8`, `rtol = 1e-6`.