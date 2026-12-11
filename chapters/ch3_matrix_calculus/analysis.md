# analysis.md – Phân tích Chương 3: Giải tích ma trận

## 1. Kết quả bản trước (kế thừa từ ZIP đầu vào)
- **71 test pass** cho 5 bài (đạo hàm số, quy tắc chuỗi/tích, bảng 9 đạo hàm, ridge, Taylor, quét hàm cấm).
- Gradient giải tích vs đạo hàm số: sai số tương đối **< 1e-6** cho cả 9 hàm ở Bài 3 (ngưỡng đề ra).
- Kiểm tra độ nhạy của test bằng **gây 10 lỗi cố ý** (quên hệ số 2, nhầm chuyển vị, đảo thứ tự nhân, quên dấu cofactor…): **10/10 bị bắt**.
- Bài 3 (hình `figures/bai3_error_vs_delta.png`): sai phân trung tâm tốt nhất tại δ ≈ 3·10⁻⁶ (sai số ≈ 7·10⁻¹²); sai phân tiến tốt nhất tại δ ≈ 10⁻⁸ (sai số ≈ 6·10⁻⁹).
- Bài 4: w* ≈ (0.07262, 1.67023), Hessian [[8.2, 20],[20, 60.2]] có det 93.64 > 0 ⇒ xác định dương.
- Bài 5 (hình `figures/bai5_taylor_error.png`): độ dốc log–log của sai số Taylor bậc 1 ≈ **2.10**, bậc 2 ≈ **3.02** (kỳ vọng 2 và 3).

## 2. Phân tích toán học
**Vì sao sai phân trung tâm tốt hơn tiến.** Khai triển Taylor: f(x+δ) = f + δf′ + δ²f″/2 + δ³f‴/6 + … Sai phân tiến giữ lại δ·f″/2 làm sai số cắt cụt (bậc δ). Sai phân trung tâm trừ f(x−δ) nên các số hạng bậc chẵn triệt tiêu, còn lại δ²f‴/6 (bậc δ²). Cùng δ = 10⁻⁵ (số đo: 5.9·10⁻⁶ so với 9.9·10⁻¹²) thì trung tâm chính xác hơn hàng trăm nghìn lần.

**Hình chữ V.** Sai số tổng = sai số cắt cụt (giảm khi δ nhỏ) + sai số làm tròn ≈ ε·|f|/δ (tăng khi δ nhỏ, ε ≈ 2.2·10⁻¹⁶). Nhánh phải dốc 1 (tiến) và 2 (trung tâm), nhánh trái dốc −1 vì chia cho δ. Đáy V đạt khi hai thành phần bằng nhau: δ ~ √ε ≈ 10⁻⁸ (tiến), δ ~ ε^(1/3) ≈ 6·10⁻⁶ (trung tâm) – khớp số đo.
> Với hàm **bậc hai** (xᵀAx), f‴ = 0 nên sai phân trung tâm chính xác về mặt đại số (vẫn có sai số làm tròn) và không có đáy V điển hình do sai số cắt cụt; vì vậy khảo sát dùng f = Σ eˣ sin x. (Test `test_quadratic_function_central_is_exact_for_all_delta` khóa điều này.)

**Hessian ridge xác định dương.** H = 2XᵀX + 2λI. Với mọi v ≠ 0: vᵀHv = 2‖Xv‖² + 2λ‖v‖² ≥ 2λ‖v‖² > 0 khi λ > 0, kể cả lúc các cột của X phụ thuộc tuyến tính (λ = 0 thì có thể chỉ nửa xác định – đã có test). Hàm L lồi chặt nên có đúng một cực tiểu toàn cục w* = (XᵀX + λI)⁻¹Xᵀy.

## 3. Trả lời 3 câu phản biện của đề
1. **Vì sao quy tắc tích/chuỗi cho hàm ma trận không giao hoán được các thừa số?** Vì tích ma trận không giao hoán, và mỗi thừa số là một ma trận có shape riêng. Chuỗi: ∇ₓg(f(x)) = ∇ₓf (n×k) · ∇_f g (k×m); đảo thành ∇_f g · ∇ₓf thì (k×m)(n×k) lệch chiều – code ném `ValueError` (test `test_chain_rule_is_not_commutative`). Ngay cả khi vuông, AB ≠ BA nên kết quả khác.
2. **AI có nhầm gradient dạng cột và dạng hàng không?** Có, ngay trong dự án này: bản đề xuất đầu của AI cho Bài 2 trả Jacobian dạng "hàng = đầu ra" (2×3), ngược với quy ước của bài giảng (3×2). Phát hiện ở Bước 2 khi đối chiếu bài giảng chương 3 và so với SymPy; sửa spec rồi mới sinh mã (xem `PROMPT_LOG.md`, Ch3-01).
3. **Vì sao δ quá nhỏ làm sai số tăng lại?** Khi δ ≈ ε thì f(x+δ) và f(x−δ) gần như bằng nhau trong số thực dấu phẩy động; phép trừ hai số gần nhau mất các chữ số có nghĩa (triệt tiêu số học), rồi chia cho δ nhỏ làm sai số tuyệt đối khuếch đại ≈ ε·|f|/δ.

## 4. Lỗi ghi nhận trong nhật ký bản trước (kế thừa, chưa xác minh lại lịch sử)
| # | Lỗi | Phát hiện ở bước | Cách sửa |
|---|-----|------------------|----------|
| 1 | Spec Bài 2 dùng sai quy ước layout (Jacobian chuyển vị) | Bước 2 (đối chiếu tài liệu lớp + SymPy), trước Cổng 1 | Sửa spec, thêm test hồi quy VD10/VD11 của bài giảng |
| 2 | Spec Bài 3 chọn hàm bậc hai để vẽ đáy chữ V – sai (trung tâm chính xác tuyệt đối) | Bước 2 (chạy thử oracle số) | Đổi sang f = Σ eˣ sin x, thêm test khóa |
| 3 | Mã dùng `np.linalg.norm` trong `src/` (vi phạm RULES) | Bước 6, bước rà hàm cấm của checklist | Tự cài `_norm2`; thêm test `test_no_banned_calls.py` quét bằng `ast` |
| 4 | Bộ quét hàm cấm bản đầu báo nhầm docstring một dòng (lỗi của test) | Bước 6 (test đỏ trên mã sạch) | Viết lại bằng `ast`, thêm test cho chính bộ quét |

## 5. Bài học / điều chỉnh flow
- Đối chiếu **tài liệu chính thức của lớp** ở Bước 2 trước khi để AI sinh mã (lỗi quy ước layout là loại lỗi "đúng toán nhưng sai quy ước", test số không bắt được).
- Đáp án tay phải được chạy bằng công cụ độc lập (SymPy/NumPy) **trước** khi ghi vào spec.
- Cần test quét hàm cấm tự động; kiểm tra bằng mắt dễ sót.
- Test nên được kiểm bằng đột biến (cố ý gây lỗi) để biết có đủ nhạy không.

## 6. Kiểm chứng thực hiện lại ngày 10/12/2026 (ChatGPT GPT-6.2)
- Bản nhận: 71 test chương + 8 pilot = 79 pass. Bản sửa: 161 test chương + 8 pilot = 169 pass, thêm 90 test chương.
- Oracle mới: SymPy đạo hàm 9 công thức trên 5 bộ dữ liệu; oracle NumPy cho khử Gauss và nghiệm ridge, SymPy cho loss/gradient/Hessian và hàm ví dụ; các input sai kiểm theo hợp đồng spec.
- Đã thấy 30 ca fail mới qua các đợt (23 audit ban đầu, 1 scanner, 5 vòng bổ sung, 1 đối xứng); tất cả được sửa, không hạ dung sai test. Xem evidence/ và prompts.md.
- Chạy lại đồ thị: forward delta 1e-8, err 6.0e-9; central delta 3.2e-6, err 6.9e-12; độ dốc Taylor 2.103 và 3.022.
- Hạn chế: chưa có mathml.py hoặc flow mới trực tiếp từ GitHub; chưa xác nhận tài liệu lớp, duyệt của Trung, vấn đáp sinh viên, tích hợp chương 2/5/6. Các ca test hữu hạn không chứng minh đúng tuyệt đối.
