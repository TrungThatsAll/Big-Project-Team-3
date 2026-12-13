> **Cập nhật 13/12/2026:** xem [HUONG_DAN_BAN_FIX.md](HUONG_DAN_BAN_FIX.md) và `evidence/repair_*.txt` cho cấu trúc, hướng dẫn và kết quả mới nhất. Các số liệu dưới đây là lịch sử.

# Chương 5 – Các bài toán tối ưu

Bản mở rộng từ bốn bài cũ; giữ API trong `chapters/ch5_optimization/mathml.py`, dùng namespace riêng cho thuật toán mới. `mathml.py` gốc là cầu nối tương thích (Ch3/pilot); không nhân đôi thuật toán. Chạy từ **thư mục gốc repo**, cần Ch2, Ch3 và pilot cùng phiên bản tương thích.

## Môi trường
- Python 3.10+ theo RULES; môi trường thực kiểm: Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, pytest 9.0.2.
- CVXOPT bắt buộc cho nghiệm thu QP theo đề; tách khỏi requirements cơ bản để không chặn các chương khác khi thiếu wheel. SciPy là backend dự phòng có ghi tên, không thay thế nghiệm thu CVXOPT.

```sh
python -m pip install -r requirements.txt
python -m pytest -q -rs chapters/ch5_optimization/tests
python -m chapters.ch5_optimization.scripts.run_demo
python -m chapters.ch5_optimization.scripts.run_team_checks
```

Ch4 có `pytest.ini` riêng; chạy ở `chapters/ch4_probability` bằng `python -m pytest -q`. Đọc `TEST_RESULT.md` trước khi nghiệm thu. Không coi test skipped là pass.

## Nội dung
1. LP nhà xuất bản, vận tải cân bằng/mở cung dư và LP tự đặt; dạng chuẩn, kiểm ràng buộc.
2. Nửa không gian; Jensen và Hessian trên 6 hàm; PSD không đồng nghĩa PD.
3. Cắt vật liệu chính xác số lượng bằng DP (API cũ `solve_cutting_stock_milp` giữ nguyên); giới hạn quy mô có chủ đích.
4. Chiếu điểm lên đa giác lồi bằng hình học; QP tổng quát CVXOPT.
5. GD fixed/decay/backtracking, có/không momentum, Newton giảm chấn; so sánh lịch sử hội tụ.
6. Lagrange cho quadratic PD có ràng buộc đẳng thức.
7. Hai đề tự đặt: LP 2 biến và hồi quy tuyến tính bằng GD so nghiệm đóng.

`spec.md` đặc tả; `analysis.md` phản biện; `ORACLE_MAP.md` ánh xạ test; `PROMPT_LOG.md` ghi quá trình thực; `evidence/` log; `figures/` đồ thị. Ch6 có thể gọi `from chapters.ch5_optimization.src.optimizers import gradient_descent` (cấu hình `gradient=` tùy chọn, kết quả `.x`, `.converged`). Không bắt Ch6 đổi API hiện hành.

Nguồn: đề BTL 26/11/2026, flow nhóm và Math_for_ML_chapter5,6.pdf, trang PDF 2–13. Slide xác nhận cắt đúng nhu cầu và vận tải mở hai chiều; xem cập nhật dưới đây.

Thử nghiệm đề xuất sửa namespace Ch4 trên bản sao riêng: 633 pass, 1 skipped khi chạy `python -m pytest -q -rs --import-mode=importlib`; chưa đưa đề xuất đó vào bản nộp Ch5.

## Cài và chạy đa nền tảng (thay hướng dẫn cũ)
Từ root repo, dùng Python 64-bit 3.11–3.13 khuyến nghị (tối thiểu 3.10). Windows, macOS, Linux: cùng một lệnh (dùng `python3` nếu máy không có alias `python`):

```sh
python -m chapters.ch5_optimization.scripts.setup_portable --require-cvxopt
```

Script tạo venv riêng ngoài repo trong `~/.team3-venvs/`, cài requirements chung, tự chọn wheel CVXOPT tương thích (`>=1.3.2,<2`), chạy native smoke và test. Không cần kích hoạt venv, không cần quyền admin. Nếu chỉ cần chạy bản portable thì bỏ `--require-cvxopt`: khi thiếu CVXOPT, các bài vẫn chạy với SciPy và báo `PORTABLE TESTS PASS; CVXOPT ACCEPTANCE PENDING` nếu test đạt. Khi có CVXOPT thật, script chạy strict. Không tự tải source để biên dịch. Cần internet hoặc wheel cache để cài thư viện mới; không bảo đảm mọi tổ hợp hệ điều hành/kiến trúc/Python.

Dùng môi trường hiện có (không tạo venv) với `--current`; kiểm thử không cài thêm bằng `--current --no-install`. Nếu pip không tìm được wheel hoặc DLL không tải, có thể dùng môi trường conda mới:

```sh
conda create -n team3-ch5 -c conda-forge python=3.12 cvxopt numpy scipy sympy matplotlib pytest scikit-learn
conda run -n team3-ch5 python -m chapters.ch5_optimization.scripts.setup_portable --current --no-install --require-cvxopt
```

Không tự sửa hệ thống conda hay cài quyền admin. API `closest_polyhedron_cvxopt` vẫn strict; `closest_polyhedron(..., backend='auto')` trả `(x, backend)` và chỉ fallback nếu native không import được. Không che lỗi bộ giải hay bài toán vô nghiệm. `backend='scipy'` chọn dự phòng rõ ràng. 4 test CVXOPT vẫn cần chạy bằng backend thật trước merge. Log portable Linux: 85 pass, 4 skip; strict exit 3 vì thiếu native. Chưa kiểm thử Windows/macOS hoặc cài wheel thành công trong môi trường này.

Nguồn: https://cvxopt.org/install/ và https://pypi.org/project/cvxopt/ .

## Đồng bộ snapshot 04cbe0baec5d1412182460b6b754fbb3f7bba931
Trung đã chuyển mã Ch5 vào thư mục chương. Test cũ được chuyển vào `tests/test_ch5_legacy.py` (giữ 20 ca, sửa oracle cắt chính xác); root `mathml.py` chuyển tiếp tới Ch5, pilot tại `flow/pivot/src/mathml_pivot.py`. Không thêm lại `chapters/mathml.py` hay `chapters/test_ch5.py`. Requirements gốc đã đủ, không ghi đè.

Slide PDF trang 11: vận tải mở S<R thêm điểm phát giả chi phí 0; dùng `transportation_standard_form(..., allow_shortage=True)`. Lượng giả là nhu cầu chưa được hàng thật đáp ứng. Bài nhà xuất bản mặc định vẫn bắt buộc giao đủ. Slide trang 10 quy định số lượng cắt bằng đúng nhu cầu. Trang 12–13 trình bày QP và CVXOPT.

Ch4 và pilot có pytest.ini riêng. Ch6 chứa bản test Ch5 cũ trùng hợp đồng lỗi (cắt dư); không chỉnh file của Ch6. Chạy các suite tách tiến trình bằng `python -m chapters.ch5_optimization.scripts.run_team_checks` hoặc `python -m chapters.ch5_optimization.scripts.setup_portable --require-cvxopt --team`. Không coi là pytest root một lần đã PASS. Xem TEST_RESULT cho số liệu mới.

## Sync 0443ac3
Pilot was removed upstream; root mathml no longer imports pilot. Team runner omits the removed suite and reports this explicitly. Old Ch5 test moved to tests/test_ch5_legacy.py; historical counts above predate this sync. Use APPLY_CH5.py (not git apply) to install this version.
