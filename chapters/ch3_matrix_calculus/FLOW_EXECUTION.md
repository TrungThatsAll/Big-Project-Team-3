# Đối chiếu Flow chính thức và thực thi Chương 3

## 1. Nguồn đã đọc
- `Big-Project-Team-3-main.zip`: `flow/RULES.md`, `flow/checklist.md`, `flow/prompt_templates.md`, `flow/risks.md`, ảnh sơ đồ `flow/893ebabdae1e2e40770f.jpg`, `flow/pivot/`, toàn bộ `mathml.py`, các API Chương 1, file Chương 2/5/6 ở gốc, cấu trúc Chương 3 đã nộp.
- `CHUONG_3_FINAL_BO_SUNG.zip`: bản cũ có bổ sung 275 test. Giữ lại nội dung này và log Windows từ repo nhóm.
- Tin nhắn Trung: đọc flow + mathml.py, vibe code từng bài, mỗi hàm có test oracle, kiểm duyệt trước commit.

## 2. Đối chiếu mathml.py
File gốc hiện chứa các hàm quy hoạch và tối ưu Chương 5: `solve_transportation_lp`, `_det_basic`, `verify_halfspace_convexity`, `check_quadratic_convexity`, `solve_cutting_stock_milp`, `polygon_to_halfspaces`, `closest_point_on_convex_polygon`. Không có API Gradient/Hessian/Jacobian Chương 3; cũng không có `matrix_multiply`. File dùng SciPy cho bài tối ưu, không sao chép các hàm đó sang `src/ch3calc`. Không sửa mathml.py của Trung. Giữ nguyên quy ước đạo hàm n×m của spec cũ; mathml.py không cung cấp quy ước Jacobian vector để xác nhận độc lập.

Tái sử dụng Chương 1 trong test tích hợp bằng `solve_linear_system`, `determinant_gauss` kết hợp Hessian và gradient Ridge; không thay backend standalone vì khác hợp đồng định thức gần suy biến và tránh phụ thuộc đường dẫn. Test tích hợp cũng gọi `check_quadratic_convexity` và `closest_point_on_convex_polygon` từ mathml.py gốc, đối chiếu NumPy và công thức tay. Chương 6 hiện có các script riêng, không gọi Ch3; chưa có tích hợp sản phẩm ML toàn chuỗi hoặc xác nhận API chung với nhóm.

## 3. Theo 9 bước và 3 cổng
| Bước | Đã thực hiện / giới hạn |
|---|---|
| 1 Spec | Giữ nguyên 5 bài, bổ sung hợp đồng copy và chạy repo. |
| 2 Oracle | Đọc Oracle map, bổ sung test copy độc lập và oracle tích hợp; 14 ca lỗi contract phát hiện trước khi sửa. |
| Cổng 1 | Có spec + oracle cho đợt sửa; đã đọc Flow và mathml.py trong snapshot. Chưa xác nhận đề/duyệt với Trung. |
| 3 Prompt | Prompt thực tế ghi trong PROMPT_LOG.md; không bịa các prompt từng hàm đã gửi trước đó. |
| 4 Sinh/sửa mã | Sửa từng nhóm: helper finite_array, docstring theo từng hàm, scanner autograd; đổi tên test và mã hóa log. Bản cũ là code đã tồn tại, không tuyên bố sinh mới từng hàm từ đầu. |
| 5 Đọc hiểu | Có giải thích công thức từng bài; sinh viên phải tự giải thích. |
| Cổng 2 | Chưa xác nhận sinh viên qua cổng này. |
| 6 Chạy test | 299/299 Ch3 trong snapshot, 479 toàn repo trừ pilot. |
| 7 Gỡ lỗi | Lưu trước/sau, lỗi copy, docstring, scanner, lỗi thu thập test. |
| Cổng 3 | Ch3 đạt trên bộ test; chưa đạt chạy toàn repo do pilot. Không thay thế bằng test đếm số lượng. |
| 8 Dọn mã | Docstring NumPy, type hints, README, giữ bản sao. |
| 9 Phản tư/log | PROMPT_LOG.md, analysis.md, checklist và evidence; phần tự phản tư cá nhân cần sinh viên. |

## 4. Lỗi chạy chung và phạm vi sửa
Trước cập nhật, `python -m pytest -q` dừng khi thu thập vì 3 lỗi:
1. `evidence/test_windows_final.txt` UTF-16LE có BOM. Đã chuyển UTF-8, giữ nguyên nội dung văn bản; không xóa bằng chứng Windows.
2. `tests/test_numerical.py` trùng module tên ở Ch1. Đổi tên file Ch3 thành `test_ch3_numerical.py`, giữ nguyên nội dung 18 test (đếm theo pytest). Khi cập nhật Git phải bỏ file tên cũ để tránh test trùng.
3. Pilot `flow/pivot/tests/test_pilot.py` import `matrix_multiply` từ `mathml`, trong khi code nằm ở `flow/pivot/mathml_pivot.py`. Không sửa flow/ do ngoài phạm vi Ch3. Đề xuất Trung sửa import của pilot và runner tương ứng, dùng module pilot rõ ràng. Đã xác nhận 7 test pilot pass khi nạp đúng module chỉ trong tiến trình Python riêng, không thay đổi file.

## 5. Kết quả kiểm thử và giới hạn
- 275 test từ bản bổ sung + 15 ca contract (5 copy + 10 file nguồn) + 8 tích hợp + 1 scanner = 299.
- 479 test khi loại riêng pilot; pilot 7 test chạy riêng. `pytest` toàn repo vẫn lỗi thu thập pilot. Không cộng số để nói 486 pass cùng một lệnh.
- `evidence/team3_*.txt`: kết quả thực tế. Hash input ZIP được lưu trong `team3_input_hashes.txt` để xác định snapshot.
- 5 bài chưa đổi công thức/đề so với bản cũ. Tolerance sai phân có giới hạn; không đảm bảo đúng mọi thang số hay ma trận kém điều kiện.
- Không chỉnh sửa Ch1, Ch2, Ch5, Ch6, flow hoặc mathml.py. Chưa commit/push bản cập nhật và chưa kiểm tra live repo. Không tự merge trước khi nhóm chấp nhận.


## 13/12/2026 – Đối chiếu requirements và Chương 4

Đọc snapshot mới cùng ZIP Ch5, `requirements.txt`, RULES, README/spec/prompt log và mã/test Ch4. Tham khảo cách Ch4 có chương trình chạy ví dụ và log kết quả; bổ sung demo 5 bài (`scripts/run_examples_ch3.py`) và `TEST_RESULT.md` cho Ch3, không thêm bài xác suất vào Ch3. NumPy/SciPy/SymPy/Matplotlib/pytest đã có; `scikit-learn>=1.4` được đề xuất bổ sung cho Oracle Ch4. Python 3.10+ theo Flow, khuyến nghị 3.13.x đã kiểm thử. Không pin cứng môi trường của mọi thành viên. Ch3 299 pass; repo trừ Ch4/pilot 542 pass, Ch4 riêng 31 pass, pilot riêng 7 pass. Lệnh gốc vẫn 5 lỗi thu thập Ch4/pilot. Giữ nguyên mã toán học, API và tests. Xem TEST_RESULT.md và evidence/requirements_*.txt. Không tự xác nhận Cổng 2 hoặc nghiệm thu toàn repo.
