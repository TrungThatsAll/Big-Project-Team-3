# Checklist trước khi commit Chương 3

| Mục | Kết quả |
|---|---|
| 5 bài, công thức, quy ước n×m, shape và biên trong spec | Đã rà từ gói đã cung cấp |
| Oracle tính tay/SymPy/NumPy độc lập với hàm đang test | Đã kiểm chứng các API chính và hàm ví dụ |
| Test thường, biên, ngẫu nhiên seed cố định | Có bộ test bổ sung; chưa xác nhận đủ đúng số lượng cho từng helper nội bộ |
| Test chạy riêng chương / kèm pilot | 161 / 169 pass |
| Không gọi hàm cấm trong src | AST scanner pass; không phải chứng minh tuyệt đối về mọi cách gọi động |
| Kiểm tra không sửa dữ liệu, dữ liệu không hữu hạn, shape | Có test hồi quy; không bao quát mọi giá trị số cực đoan |
| Log thật, bằng chứng trước/sau, phân tích, 2 hình | Có |
| Quy tắc làm từng hàm và lịch sử commit cũ | Gói cũ đã chứa code; không thể tái tạo lịch sử thật. Phiên này kiểm hồi quy theo nhóm hàm, không giả lập commit |
| mathml.py / flow mới nhất từ GitHub | CHƯA xác nhận (thiếu file, repo trả 404) |
| Trung duyệt đề và tích hợp API của cả nhóm | CHƯA xác nhận |
| Cổng 2: sinh viên tự giải thích | Người làm tự thực hiện, chưa tick |
| Commit/push | Chưa thực hiện trên repo nhóm |

Không coi các dòng chưa xác nhận là đã hoàn thành. Chỉ đưa thư mục chương vào nhánh cá nhân, giữ nguyên flow và các chương khác của nhóm.
