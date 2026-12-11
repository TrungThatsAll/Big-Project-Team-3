# prompts.md – Prompt tiêu biểu Chương 3

> Các mục Ch3-01 đến Ch3-03 dưới đây được giữ nguyên từ ZIP đầu vào; thông tin công cụ và lịch sử cũ là ghi nhận kế thừa, không được xác thực độc lập trong phiên ngày 10/12/2026.

> **Công cụ AI:** Claude (Sonnet 5.5, claude.ai), phiên làm việc ngày 30/11/2026.
> **Trung thực:** các mục dưới là những gì thực sự xảy ra trong phiên này (prompt của sinh viên viết nguyên văn,
> lỗi của AI là lỗi thật được phát hiện qua flow). Bản đầy đủ: `../../PROMPT_LOG.md`.
> Khi từng thành viên tự hỏi AI khi làm tiếp, hãy **thêm prompt thật của mình vào đây**, đừng sửa/xóa mục cũ.

### [Ch3-01] Đặc tả 5 bài + oracle (Bước 1–2) – AI trả lời SAI ở hai chỗ
- **Prompt (sinh viên):** "Bạn có muốn mình dựng sẵn thư mục `ch3_matrix_calculus/` (có `spec.md` cho 5 bài) … yes"
- **AI trả lời:** bảng 5 bài kèm đáp án Bài 2: ∇(g∘f) = [[1,1,0],[−1,0,1]]; và khảo sát δ bằng xᵀAx.
- **Kiểm chứng:** đối chiếu bài giảng chương 3 (VD11) + SymPy; chạy thử đáy chữ V.
- **Kết quả: SAI.** (a) Bài giảng dùng ∇f là ma trận n×m (đáp án đúng là chuyển vị, 3×2), và Bài 2 trùng đề mẫu VD11;
  (b) xᵀAx là hàm bậc hai nên sai phân trung tâm chính xác tuyệt đối, không có đáy V.
- **Prompt sửa lỗi:** "tham khảo … rồi tuân thủ 3.3 để tạo cái chương 3 mà tôi đã chọn" (kèm các flow của Dũng, Khải).
- **Kết quả cuối:** spec ghi rõ quy ước layout; Bài 1–2 đổi thành biến thể; Bài 3 dùng f = Σ eˣ sin x.
- **Bài học:** đối chiếu tài liệu lớp ở Bước 2.

### [Ch3-02] Sinh mã theo spec (Bước 3–6) – AI vi phạm quy tắc hàm cấm
- **Prompt:** (cùng prompt "…tạo cái chương 3…"; RULES.md và spec.md là ngữ cảnh) – sinh `numerical`, `derivative_table`, `chain_product`, `ridge`, `taylor`, `analysis_tools`.
- **Kết quả lần 1:** 69/69 test pass, **nhưng** bước rà hàm cấm (checklist mục 3) thấy `np.linalg.norm` trong `analysis_tools.py`.
- **Nguyên nhân:** test oracle không cấm hàm này trong `src/`; AI quen dùng `np.linalg.norm`.
- **Sửa:** tự cài `_norm2`; thêm `tests/test_no_banned_calls.py` (quét bằng `ast`).
- **Bài học:** quy tắc cấm phải được kiểm tra bằng máy, không bằng mắt.

### [Ch3-03] Kiểm tra độ nhạy của test (đột biến)
- **Việc làm:** cố ý chèn 10 lỗi quen thuộc vào bản sao (quên hệ số 2, nhầm chuyển vị, đảo thứ tự nhân, bỏ dấu cofactor …).
- **Kết quả:** 10/10 bị test bắt. Không phát hiện lỗ hổng của bộ test ở các lỗi đã thử.

### Việc sinh viên phải tự làm tiếp (không thay được bằng AI)
- Đọc từng hàm trong `giai_thich_code.md`, tự giải thích bằng lời của mình (Cổng 2) trước khi vấn đáp.
- Thêm vào mục này **ít nhất 1 prompt riêng** do chính mình hỏi AI và kết quả.

## [Ch3-04] Phiên thực hiện và rà soát 10/12/2026
- Công cụ: ChatGPT (GPT-6.2).
- Prompt nguyên văn của người dùng: “hãy thực hiện nhiệm vụ Trung đã giao cho tui, sản phẩm tui chọn làm là Chương 3”. Kèm ảnh yêu cầu Trung, CODE TOÁN.zip và văn bản đã dán.
- Đọc RULES/spec/prompt templates/checklist/risks/flow; chọn giữ 5 bài và API từ ch3_pack.zip. Bản flow.zip riêng là bản cũ hơn; không thay flow chung. Không tìm thấy mathml.py trong cả hai ZIP; truy cập repo báo 404.
- Chạy baseline: 79 passed. Viết thêm test trước khi chỉnh các hàm đã có (đây là kiểm thử hồi quy, không phải tuyên bố sinh toàn bộ mã từ đầu trong phiên này).
- Lần 1: 23 fail / 54 pass trong test audit mới. Ví dụ `solve_gauss([[1e-15]], [1e-15])` đáng lẽ trả [1] nhưng báo suy biến; NaN/Inf và output Jacobian không đúng shape không bị từ chối. Sửa từng nhóm hàm với kiểm tra hữu hạn/shape và pivot tương đối.
- Lần 2: scanner cũ bỏ lọt alias `import numpy as n; n.linalg.solve(a,b)`; test scanner 1 fail / 2 pass. Sửa phân giải import/alias và cấm polyfit trong src do dùng solver dựng sẵn gián tiếp; thay slope bằng công thức tự cài.
- Lần 3: 5 fail / 78 pass khi bổ sung Taylor broadcasting và Hessian SPD nhỏ. Sửa kiểm shape trước phép trừ; chuẩn hóa H.
- Lần 4: 1 fail / 88 pass khi kiểm H không đối xứng có thang 1e-15. Sửa so đối xứng sau chuẩn hóa.
- Kết quả cuối: 169 pass (161 chương + 8 pilot); tái tạo hình. Bằng chứng terminal trong evidence/. Không bịa lời nhắn sửa lỗi của sinh viên; các bước trên là thao tác thực tế của AI trong một yêu cầu hiện tại.
- Việc cần người dùng làm: tự đọc và giải thích mã; xác nhận đề và interface mathml.py với Trung; commit nhánh cá nhân sau khi đối chiếu.
- Kiểm tra lệnh chạy riêng chương trong cây repo: ban đầu `-o pythonpath=src` gây 7 lỗi import vì pytest lấy rootdir là gốc repo. Thêm `tests/conftest.py` dùng đường dẫn tuyệt đối theo file, không cần đổi cấu hình nhóm. Chạy lại ở gốc và từ thư mục chương.
