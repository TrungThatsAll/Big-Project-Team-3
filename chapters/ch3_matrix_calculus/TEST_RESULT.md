# Kết quả kiểm thử Chương 3 – đối chiếu requirements và Chương 4

Snapshot `Big-Project-Team-3-main-(1).zip`, commit ghi trong ZIP: `0b1f51724534c49d0ef0c3eeb7aa1de896c36a21`.
Môi trường Python 3.13.5, xem `evidence/requirements_env_20261213.txt`.

| Phạm vi | Lệnh / phương pháp | Kết quả | Log |
|---|---|---|---|
| Chương 3 | `python -m pytest chapters/ch3_matrix_calculus/tests -q` | 299 pass | `requirements_ch3_test.txt` |
| Repo trừ Ch4 và pilot | `python -m pytest -q --ignore=chapters/ch4_probability/tests --ignore=flow/pivot/tests` | 542 pass (gồm Ch3) | `requirements_repo_excluding_ch4_pilot.txt` |
| Chương 4 riêng | Trong `chapters/ch4_probability`: `python -m pytest -q` | 31 pass; cảnh báo docstring escape | `requirements_ch4_isolated.txt` |
| Pilot riêng | Nạp `flow/pivot/mathml_pivot.py` dưới tên `mathml` trong tiến trình riêng rồi pytest `flow/pivot/tests` | 7 pass | `requirements_pilot_isolated.txt` |
| Ch5 ZIP tham khảo | Tại gốc ZIP Ch5: `python -m pytest -q test_ch5.py` | 20 pass | `requirements_ch5_reference.txt` |
| Toàn repo | `python -m pytest -q` | 5 lỗi thu thập | `requirements_full_repo_errors.txt` |
| Demo Ch3 | `python chapters/ch3_matrix_calculus/scripts/run_examples_ch3.py` | Chạy và in 5 bài | `requirements_demo_ch3.txt` |

Log nằm trong `evidence/`. Không cộng kết quả riêng để nói lệnh toàn repo đã pass.

## Lỗi tích hợp chung cần nhóm xử lý

- Ch4: chạy từ gốc không thấy `main_bai1`, `main_bai2`, `main_bai3` vì `pythonpath=src` trong pytest.ini cục bộ không được áp dụng khi chạy từ gốc. `test_mathml.py` import nhầm `mathml.py` gốc (Ch5). Đề xuất nhóm dùng tên package riêng và import rõ nguồn, hoặc runner tách tiến trình.
- Pilot: `from mathml import matrix_multiply` trỏ tới file gốc không có hàm đó; code thực ở `flow/pivot/mathml_pivot.py`.
- Ch4 cần `scikit-learn` để đối chiếu `CategoricalNB`; thêm dependency vào requirements chung. Không thêm vào mã nguồn Ch3.
- `mathml.py` trong ZIP Ch5 giống byte với file gốc snapshot; không ghi đè hay sửa Ch5.
- Đợt này giữ nguyên src và tests Ch3; chỉ thêm demo, tài liệu và khai báo dependency thiếu. Không sửa Ch4/pilot. Các cổng cá nhân/nhóm chưa nghiệm thu không được đánh dấu đã đạt.
