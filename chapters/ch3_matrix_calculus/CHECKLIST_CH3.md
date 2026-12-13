# Checklist Chương 3 – theo 11 tiêu chí `flow/checklist.md` của nhóm

Đối chiếu ngày 13/12/2026 với bản repo ZIP được cung cấp. Trạng thái dưới đây là kết quả kiểm tra kỹ thuật, không thay cho người phụ trách tự nghiệm thu.

| # | Tiêu chí | Trạng thái và bằng chứng |
|---|---|---|
| 1 | Spec, công thức, shape, biên | Có `spec.md`; chưa xác nhận đề gốc với Trung. |
| 2 | Oracle độc lập trước sinh mã | Có Oracle map, các vòng hồi quy mới viết trước sửa; lịch sử sinh mã ban đầu không thể xác minh đầy đủ. |
| 3 | Không dùng hàm cấm | Scanner AST pass; bổ sung autograd theo RULES chính thức. Không bảo đảm phát hiện mọi gọi động. |
| 4 | Không mutate, bản sao float64 | `finite_array` dùng `np.array(...,copy=True)`; test trước/sau. |
| 5 | Type hints, NumPy docstring, PEP 8 | Kiểm tra AST toàn bộ hàm src (kể cả hàm lồng), bổ sung đủ 4 mục docstring; chưa chạy linter PEP 8 toàn bộ. |
| 6 | Biên và tol=1e-12 | Có test đầu vào sai, pivot, suy biến. Giải hệ dùng pivot tương đối 1e-12. Det chỉ dừng ở pivot đúng 0 để giữ cofactor nhỏ khác 0; cần Trung xác nhận ngoại lệ so sánh 0. |
| 7 | 2 chuẩn, 2 biên, 1 seed; pass | 299 ca Ch3 pass trong repo; bảng oracle bao phủ hàm chính và helper. Chưa chứng minh đầy đủ cách phân loại 5 ca riêng từng helper theo DoD; không tick đủ thay sinh viên. |
| 8 | atol=1e-8 hoặc rtol=1e-6 | Các test tích hợp dùng ngưỡng này; vài test Hessian sai phân cũ dùng dung sai rộng hơn, khảo sát sai số cố tình xét delta cực nhỏ. Không tuyên bố mọi ca đạt cùng một ngưỡng. |
| 9 | Cổng 2 – tự giải thích | CHƯA xác nhận, sinh viên tự thực hiện. |
| 10 | PROMPT_LOG.md | Có nhật ký thật phiên bổ sung; `prompts.md` giữ lịch sử kế thừa chưa xác minh độc lập. |
| 11 | Git commit theo bước nhỏ | Bản cũ đã nộp theo xác nhận người dùng; bản cập nhật chưa push. Không dựng lịch sử giả. |

**Tích hợp:** 479 test pass khi loại pilot, 7 pilot pass khi chạy riêng đúng module. `pytest` toàn repo vẫn lỗi pilot từ snapshot gốc. Không sửa phần nhóm ngoài Chương 3. Chưa được coi là đủ điều kiện hợp nhất chính thức nếu nhóm chưa giải quyết lỗi pilot và các cổng còn thiếu.


## 13/12/2026 – Đối chiếu requirements và Chương 4

Đọc snapshot mới cùng ZIP Ch5, `requirements.txt`, RULES, README/spec/prompt log và mã/test Ch4. Tham khảo cách Ch4 có chương trình chạy ví dụ và log kết quả; bổ sung demo 5 bài (`scripts/run_examples_ch3.py`) và `TEST_RESULT.md` cho Ch3, không thêm bài xác suất vào Ch3. NumPy/SciPy/SymPy/Matplotlib/pytest đã có; `scikit-learn>=1.4` được đề xuất bổ sung cho Oracle Ch4. Python 3.10+ theo Flow, khuyến nghị 3.13.x đã kiểm thử. Không pin cứng môi trường của mọi thành viên. Ch3 299 pass; repo trừ Ch4/pilot 542 pass, Ch4 riêng 31 pass, pilot riêng 7 pass. Lệnh gốc vẫn 5 lỗi thu thập Ch4/pilot. Giữ nguyên mã toán học, API và tests. Xem TEST_RESULT.md và evidence/requirements_*.txt. Không tự xác nhận Cổng 2 hoặc nghiệm thu toàn repo.
