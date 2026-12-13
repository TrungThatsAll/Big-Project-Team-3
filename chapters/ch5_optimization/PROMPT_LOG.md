# Nhật ký thực hiện có AI hỗ trợ

Nguồn nạp: đề BTL Phương pháp toán cho Máy học với Vibe Coding, flow/RULES.md, checklist.md, mã Ch5 cũ và snapshot repo nhóm. Không có transcript đầy đủ của các phiên trước; không tạo prompt hoặc câu trả lời giả.

## Prompt người dùng thực tế (trích)
- “chương 5 thiếu nhưng gì” → rà soát 4 bài và 20 test cũ; đối chiếu yêu cầu gốc, phát hiện thiếu GD/Newton/Lagrange/QP/ML và tài liệu.
- “token bạn nhiều nên là đẩy mạnh tốc độ kèm sự chính xác để fix những gì cần thiết” → chốt đặc tả/Oracle trong spec, bổ sung theo nhóm thuật toán, chạy test hồi quy.
- “hãy làm tất cả nhũng gì có thể để cân bằng chương 5 đều phù hợp để hợp nhất với toàn bộ dự án nhen” → rà soát hai bản mathml.py trùng, tạo cầu nối gốc, kiểm tra liên chương và pilot.

## Lỗi và cải tiến quan sát thực tế
- Bản cũ 20 test pass nhưng regression phát hiện 7 trường hợp fail: PSD singular, zero Hessian, cắt dư, nhu cầu phân số, ngôi sao, đỉnh lặp, NaN. Log `before_regression.txt`; sửa PSD bằng Jacobi Ch2, DP chính xác, kiểm halfspaces và finite; chạy lại.
- Bổ sung tests trước module mới: lỗi import dự kiến trong `before_extensions.txt`, sau đó triển khai module và kiểm oracle.
- Bản cầu nối root lần đầu test riêng thất bại vì pytest prepend đưa chapters/ lên trước root. Sửa test tích hợp thành tiến trình Python mới chạy từ repo root; không làm giả module cache. Test toàn nhóm vẫn cần xử lý namespace Ch4.
- CVXOPT thiếu trong môi trường hiện tại, pip không tìm được bản cài. Không biến skipped thành pass.

Phần sinh viên cần hoàn thành: đọc và tự giải thích mã, xác nhận các giả định với đề slide, lưu các prompt bổ sung của chính mình, chạy Windows/CVXOPT, commit nhỏ và review. Không coi tài liệu này là bằng chứng cho quá trình sinh viên tự thực hiện từng bước trước đây.

Bản sao tích hợp thử nghiệm: đổi import Ch4 để không đụng module mathml gốc, giữ chế độ chạy script trực tiếp; chạy toàn bộ với importlib đạt 633 pass, 1 skipped. Không sửa Ch4 trong patch nộp Ch5.

## Bổ sung nghiệm thu CVXOPT
Yêu cầu người dùng: fix backend CVXOPT. Thử pip cài 1.3.2 và tải wheel chính thức nhưng môi trường không tải được. Bổ sung kiểu double rõ ràng, lỗi import dễ hiểu, 4 ca test nghiệm giải tích/hình học và script nghiệm thu strict. 73 pass / 4 skip; strict exit 1 vì chưa có backend. Không tuyên bố solver đã chạy.

## Portable setup
Yêu cầu thực tế: “fix để mọi máy chạy hok vướng” và nhấn mạnh bước cài backend. Tách requirements native, tạo venv tự động, dùng wheel tương thích, bổ sung QP SciPy dự phòng có tên backend rõ ràng. 85 pass, 4 skip; strict exit 3.

## Đồng bộ repo mới
Log người dùng: `chapters/mathml.py: No such file or directory`, `chapters/test_ch5.py: No such file or directory`, `requirements.txt: patch does not apply`. Snapshot mới cho thấy file đã chuyển vào Ch5; Ch6 có bản sao, pilot chuyển vào src; requirements đã đủ. Sửa namespace, chuyển test Ch5 sang tên riêng, giữ các chương khác. Đối chiếu PDF trang 10–11: cắt đúng nhu cầu, vận tải mở S<R có điểm phát giả. Thêm 2 oracle test. Kiểm thử theo tiến trình riêng để không che lỗi hợp đồng cũ.


## 13/12/2026 — sửa bản upload bị làm phẳng
- Prompt người dùng: “fix ch5 cho chạy mượt đi ạ”.
- ChatGPT: tái hiện 3 lỗi collection, khôi phục cấu trúc và mã nguồn từ ZIP lồng, khôi phục bridge, tách import CH4, sửa runner; không chỉnh assertions của bộ test CH5 hiện hành.
- Kết quả: 87 passed, 4 skipped (CH5); 647 passed, 4 skipped (toàn repo), CVXOPT native chưa nghiệm thu. Xem evidence/repair_*.txt.
