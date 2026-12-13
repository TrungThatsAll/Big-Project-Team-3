# Cập nhật sửa cấu trúc CH5 — 13/12/2026

- ZIP đầu vào `Big-Project-Team-3-main (2).zip` chứa CH5 bị làm phẳng. Khôi phục `src/`, `tests/`, `scripts/`, `evidence/`, `figures/` và `mathml.py` mới từ `CH5_FINAL.zip` nằm trong ZIP đầu vào. Không viết lại thuật toán từ đầu.
- `test_ch5.py` cũ có cùng 20 tên test với `tests/test_ch5_legacy.py` nhưng oracle cắt thanh cũ cho phép cắt dư, trái đặc tả cắt đúng nhu cầu. Giữ nguyên 20 ca cập nhật theo spec và lưu bản cũ tại `evidence/legacy_original_test_ch5.py.txt` để đối chiếu; không tính hai lần cùng bộ test. Không thay assertions trong 4 tệp test hiện hành, không thêm skip hoặc ignore.
- Khôi phục `mathml.py` gốc làm cầu nối CH5, đồng thời cho phép gọi API xác suất CH4. `pytest.ini` gốc khai báo pythonpath để `pytest` và `python -m pytest` đều chạy từ root. Sửa import CH4 trong 3 chương trình, 4 tệp test và conftest để tránh xung đột; không đổi thuật toán hay assertions CH4. CH1, CH2, CH3, CH6 và pilot giữ nguyên mã nguồn.
- Script `run_team_checks` chạy toàn repo một lần, không loại test; `verify_cvxopt` trả exit 3 khi native backend không có.
- Thực kiểm Linux/Python 3.13.5: CH5 **87 passed, 4 skipped, exit 0**; toàn repo **647 passed, 4 skipped, 30 warnings, exit 0**. Cả 4 skip là test native CVXOPT do không cài được wheel trong môi trường này, không tính là pass. Demo chạy thành công với SciPy; 4 hình được sinh lại. Windows và native CVXOPT của bản ZIP này chưa được xác nhận. Log mới ở `evidence/repair_*.txt`. Số liệu phía dưới là lịch sử, không phải nghiệm thu hiện hành.

## Chạy từ thư mục gốc repository đã giải nén

```sh
python -m pip install -r requirements.txt
python -m pip install -r chapters/ch5_optimization/requirements-cvxopt.txt
python -m chapters.ch5_optimization.scripts.verify_cvxopt
python -m pytest -q -ra
python -m chapters.ch5_optimization.scripts.run_demo
```

Nếu đã có môi trường Python đủ thư viện, bỏ qua hai lệnh pip install. Nghiệm thu strict chỉ khi 91 test CH5 đều pass, không skip. Toàn repo hiện có 651 test; cần kiểm tra số liệu thực tế sau khi cài CVXOPT.

**Nộp thủ công:** thay thế cả thư mục `chapters/ch5_optimization/` cũ bằng thư mục đúng cấu trúc; không chép dồn tệp vào cùng một cấp, không giữ `test_ch5.py` cũ hay `CH5_FINAL.zip` lồng. CH5 cần các thư viện CH2/CH3 và cầu nối `mathml.py` ở root. Bản chỉ CH5 không phải một repository độc lập. Bản full có các sửa tích hợp; trưởng nhóm cần xem xét các tệp ngoài CH5 trước khi merge. Không ghi đè các thay đổi mới trên GitHub một cách tự động.
