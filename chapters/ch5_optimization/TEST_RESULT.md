> **Cập nhật 13/12/2026:** xem [HUONG_DAN_BAN_FIX.md](HUONG_DAN_BAN_FIX.md) và `evidence/repair_*.txt` cho cấu trúc, hướng dẫn và kết quả mới nhất. Các số liệu dưới đây là lịch sử.

# Báo cáo kiểm thử

Đọc log thực trong `evidence/`; không tính skipped là đạt. Python 3.13.5 Linux, chi tiết `environment.txt`. Bản cũ 20 pass. Bản cập nhật 73 pass, 1 skipped (CVXOPT thiếu). Ch4 chạy riêng 31 pass. Test tích hợp gồm pilot chạy từ gốc với `--ignore=chapters/ch4_probability`; xem log mới nhất `integration_excluding_ch4.txt`.

`collection_before_root_bridge.txt` là log lịch sử 5 lỗi import trước cầu nối; cầu nối khắc phục pilot, nhưng Ch4 cần namespace riêng hoặc chạy tách tiến trình. Không tự sửa mã Ch4. Đồ thị sinh từ demo thực; QP hình học chạy, QP CVXOPT chưa chạy. Chưa thử Windows, phiên bản thư viện tối thiểu hay repo GitHub live.

Khi cài được CVXOPT: `python -m pytest -q -rs chapters/ch5_optimization/tests/test_ch5_legacy.py chapters/ch5_optimization/tests` phải không còn skipped trước nghiệm thu. Kiểm tra demo CVXOPT và so nghiệm với hình học. Sau đó chạy toàn bộ theo hướng dẫn README, xử lý import Ch4 với Trung nếu muốn một lệnh duy nhất.

## Tổng hợp bản cuối
- Ch5: 73 passed, 1 skipped.
- Tất cả trừ Ch4, **bao gồm pilot**: 602 passed, 1 skipped (1 warning).
- Ch4 nguyên bản chạy riêng: 31 passed.
- Bản sao thử nghiệm sau đề xuất sửa import Ch4, chạy `python -m pytest -q -rs --import-mode=importlib`: 633 passed, 1 skipped (30 warnings chủ yếu escape sequence ở docstring). Log `integration_with_proposed_ch4_patch.txt`. Đây không phải trạng thái repo thật và đề xuất không nằm trong patch nộp Ch5.

## Bổ sung kiểm thử CVXOPT
Các số liệu trên là lịch sử của bản trước. Xem `evidence/cvxopt_fix_local.txt` và `evidence/cvxopt_strict_local.txt` cho bản này. Native wheel không tải được ở môi trường AI; không tuyên bố pass backend. Dùng script verify_cvxopt trên máy có CVXOPT.

Bản bổ sung: 73 passed, 4 skipped (CVXOPT chưa có). Strict script exit 1 tại import cvxopt, đúng mục tiêu không báo PASS giả.

## Bản portable mới nhất
85 passed, 4 skipped native CVXOPT; tích hợp trừ Ch4 (gồm pilot): 614 passed, 4 skipped, 1 warning. Demo QP SciPy trả [6,4]. Strict setup exit 3 đúng khi thiếu native. Log `evidence/portable_*.txt`. Chưa chạy trên Windows/macOS; chưa thử được đường cài tự động thành công do môi trường không có wheel. Các con số cũ chỉ là lịch sử.

## Snapshot mới 04cbe0baec5d1412182460b6b754fbb3f7bba931
Python 3.13.5 Linux: Ch5 87 passed, 4 skipped (CVXOPT). Core Ch1/2/3/5/6 chạy importlib, loại Ch4/pilot/test Ch5 sao chép trong Ch6: 609 passed, 4 skipped. Ch4 riêng 31 passed; pilot riêng 7 passed; test Ch5 sao chép trong Ch6 chạy theo mathml riêng 20 passed (trùng bộ cũ, không tính là kiểm chứng triển khai mới). Tổng kiểm thử không tính bản sao: 647 passed, 4 skipped qua các tiến trình riêng. `latest_legacy_conflict.txt` ghi lỗi khi test Ch5 cũ của Ch6 gọi API root mới; oracle cũ yêu cầu counts[0]=4 với mẫu cắt 2 đoạn, trái nhu cầu chính xác 7 đoạn. Không sửa file Ch6; cần Trung thống nhất loại bản sao/làm mới oracle trước khi chạy toàn bộ root một lần. `latest_team_isolated.txt` chứa log chạy thật; strict exit 3 vì thiếu CVXOPT (`latest_strict.txt`). Không tuyên bố đã nghiệm thu CVXOPT hoặc Windows/macOS. Requirements gốc không sửa.

## Sync 0443ac3
Previous results include the old pilot. The updated team runner omits pilot if absent. See evidence/sync_no_pilot.txt for the simulated current layout. Native CVXOPT remains pending until tested.
