# PROMPT_LOG – Chương 3

Nhật ký các phiên trước được giữ nguyên trong [`prompts.md`](prompts.md). Các nội dung trước đây là lịch sử kế thừa; không xác nhận thay sinh viên hoặc dựng thêm prompt giả. Dưới đây là phiên làm việc thực tế sau khi có snapshot của nhóm.

## Ch3-06 — Đối chiếu repo nhóm (13/12/2026)
- Công cụ: ChatGPT GPT-6.2.
- Prompt nguyên văn người dùng: “nè đối chiếu gì thì đối chiếu i”, đính kèm `Big-Project-Team-3-main.zip`. Yêu cầu kế thừa: bổ sung vào bản cũ đã nộp.
- Đọc ảnh Flow 9 bước/3 cổng, RULES, checklist, prompt_templates, risks, pilot và mathml.py thật trong ZIP. So sánh API; không sửa mathml.py hoặc Flow chung.
- Thực tế: chạy pytest baseline toàn repo, gặp 3 lỗi thu thập (UTF-16LE, trùng tên test, pilot import sai). Lưu `team3_repo_before.txt`.
- Bước spec/oracle cho đợt sửa: `finite_array` phải trả mảng float64 độc lập, đối chiếu mảng gốc trước/sau mutate kết quả; AST kiểm 4 section docstring và annotations. Viết `test_team3_contract.py`, chạy trước sửa: 14 fail, 1 pass (5 ca copy, 9 file thiếu section, __init__ không có hàm). Lưu `team3_contract_before.txt`.
- Chẩn đoán: np.asarray có thể trả alias của đầu vào float64; docstring mô tả ngắn chưa đủ NumPy style. Sửa helper bằng np.array(..., copy=True); bổ sung Parameters, Returns, Raises, Complexity theo shape từng hàm, kể cả callable Taylor và hàm val lồng. Không đổi công thức 5 bài.
- Lỗi scanner: RULES chính thức cấm autograd, nhưng scanner chưa liệt kê. Viết test trước, 1 fail/3 pass; thêm autograd vào danh sách; 4 pass. Bằng chứng `team3_scanner_before.txt`, `team3_scanner_after.txt`.
- Khắc phục tích hợp thuộc Ch3: đổi tên test_numerical.py thành test_ch3_numerical.py (giữ nội dung), chuyển log Windows UTF-16 thành UTF-8 (giữ nội dung). Không sửa pilot. Viết 8 test oracle tích hợp với API Ch1 và mathml.py, so nghiệm và Hessian với NumPy/công thức tay, kiểm chiếu điểm đa giác.
- Sau sửa: 299 test Ch3 pass, 479 toàn repo trừ pilot; pilot riêng 7 pass khi nạp đúng module. Lệnh toàn repo vẫn lỗi pilot; xem log. Đây là đợt sửa code đã tồn tại, không phải ghi lại lịch sử sinh mã từ đầu hoặc 5 prompt mới do sinh viên tự nhập.
- Cổng 2: sinh viên chưa tự giải thích trực tiếp cho AI/Trung, không tick. Cổng 3 chung còn lỗi pilot. Bản cập nhật chưa commit/push; cần xác nhận của nhóm.

## Gợi ý thực hành thêm (chưa thực hiện, không phải bằng chứng)
Sinh viên chọn từng hàm trong `ORACLE_MAP.md`, gửi prompt theo mẫu 2 của Flow, tự giải thích bằng lời mình và ghi phản hồi thật. Nếu phát hiện sai, dùng mẫu 3 với input tối thiểu/actual/expected; thêm regression test trước khi sửa. Không copy mục này như lịch sử đã xảy ra.

## Ch3-07 — Đối chiếu requirements và tham khảo Ch4/Ch5 (13/12/2026)
- Công cụ: ChatGPT GPT-6.2. Yêu cầu thực tế: “đối chiếu vs file tổng và chương 4 oke rồi thì úp hợp nhất, Chương 3 của tui kham thảo chương 4 có gì cần thì thêm rồi hợp nhất chung lun”.
- Đọc RULES, checklist, root requirements, mã/test/README Ch4, ZIP Ch5 và Ch3 hiện hành. Xác định thiếu scikit-learn cho Oracle Ch4; không thiếu dependency trực tiếp Ch3.
- Chẩn đoán lệnh pytest toàn repo: thiếu đường dẫn src Ch4 và trùng tên mathml giữa Ch4, Ch5, pilot. Kiểm tra Ch4 và pilot riêng. Chỉ bổ sung dependency chung, demo gọi API sẵn có, README, báo cáo và log Ch3; không sinh lại hàm toán hoặc sửa test để pass.
- Kết quả và hạn chế: xem TEST_RESULT.md. Lịch sử phiên cũ được giữ lại, không tạo prompt/commit giả. Chưa thực hiện push/merge trên GitHub.
