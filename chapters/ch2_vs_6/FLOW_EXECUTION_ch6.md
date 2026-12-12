# Biên bản flow 9 bước – Chương 6

Áp dụng flow chung của nhóm; bảng dưới ghi bằng chứng thật trong thư mục này.
Không tự xác nhận Gate 1/Gate 2 thay sinh viên.

| Bước / cổng | Bằng chứng hiện có | Trạng thái |
|---|---|---|
| 1. Spec | `spec_ch6.md` (bài 6.1–6.4, shape, biên, dung sai) | Có tài liệu |
| 2. Oracle | `spec_ch6.md` mục oracle; `test_ch6.py` (tính tay + thư viện chỉ trong test) | Có tài liệu; thứ tự chốt oracle trước khi sinh mã không kiểm chứng được từ repo |
| Gate 1 | Đặc tả + oracle | **Chờ sinh viên duyệt** |
| 3. Prompt | `prompts_ch6.md` (mẫu), `PROMPT_LOG_ch6.md` (thực tế) | Có log phiên hiện tại; thiếu log các phiên trước |
| 4. Sinh mã | 4 module `ch6_*.py`; sửa validate/reset state, thêm 6.3–6.4 | Có bản sửa; không giả nhận lịch sử commit nhỏ |
| 5. Đọc hiểu | `analysis_ch6.md`, `giai_thich_code_ch6.md`, 5 câu hỏi phản biện | Tài liệu hỗ trợ, cần tự giải thích |
| Gate 2 | Tự giải thích bằng lời | **CHƯA xác nhận** |
| 6. Test | `test_ch6.py`, `results_ch6/pytest_output.txt` | 32/32 pass |
| 7. Debug và lặp | Sửa `x.ndim` trước chuẩn hoá; sửa điều kiện suy biến Ridge | Có bằng chứng |
| Gate 3 | Bộ test định lượng pass, sai số theo oracle | Đạt trong phạm vi test đã chạy; không bảo đảm mọi đầu vào |
| 8. Dọn mã | README, docstring, demo, experiment, log | Có bản cập nhật |
| 9. Phản tư | `PROMPT_LOG_ch6.md`, `analysis_ch6.md` | Phần kỹ thuật có; phản tư cá nhân chưa xác nhận |

## Checklist 11 mục

1. Spec – có.
2. Oracle độc lập – có, trong spec và test.
3. Không hàm cấm – kiểm bằng AST.
4. Không mutate – có test bất biến.
5. Type hints/docstring – có; chưa chạy linter.
6. Biên và dung sai – có, ghi rõ trong spec.
7. Test – 32/32 pass.
8. Sai số – `atol=1e-8…1e-12`, `rtol=1e-6`.
9. Tự giải thích – **chưa** (của sinh viên).
10. Prompt log – có phiên hiện tại, cần bổ sung phiên trước.
11. Commit – **chưa**.

**Không xác nhận cả 3 gate đã vượt qua.** Gate 1 và Gate 2 cần chính thành viên phụ
trách; bản này chỉ cung cấp tài liệu và bằng chứng để review.
