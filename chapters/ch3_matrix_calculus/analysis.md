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


## 7. Rà soát bổ sung 13/12/2026

Giữ nguyên nội dung 5 bài, API công khai và bộ 161 test. 67 ca hồi quy mới được viết trước khi sửa các hàm liên quan; 55 fail và 12 pass ở bản nhận. Số ca fail không phải số lỗi nguyên nhân gốc độc lập. Sau sửa, bổ sung 47 ca oracle theo nhóm hàm, tổng 275/275 pass trên môi trường rà soát. Bảng đối chiếu `ORACLE_MAP.md` chỉ ra oracle cụ thể; không dùng kết quả từ chính hàm đang test để làm đáp án kỳ vọng.

- Bài 1–2: tách buffer Jacobian để tránh alias, chuẩn hóa bước δ; các hàm ví dụ có validation shape và hữu hạn.
- Bài 3: giữ định thức nhỏ khác 0; tách quy tắc pivot tính định thức khỏi dung sai từ chối giải hệ. Chuẩn Euclid tính theo thang giúp tránh mất độ lớn trung gian.
- Bài 4: kiểm tra tham số vô hướng λ và tol, không chấp nhận w=None khi tính loss/gradient; oracle SymPy và nghiệm least-squares mở rộng.
- Bài 5: giữ công thức, đối chiếu Taylor với đa thức bậc hai tại tâm khác 0 và độ dốc của hàm lũy thừa.
- Tái tạo hình: forward δ tốt nhất 1.0e-8, sai số 6.0e-9; central δ tốt nhất 3.2e-6, sai số 6.9e-12; độ dốc Taylor 2.103 và 3.022 (xem `review_figures.txt`). Kết quả có thể thay đổi nhẹ theo môi trường.

**Hạn chế:** bản rà soát chỉ trên ZIP đã gửi. Chưa có Flow mới và `mathml.py` của Trung; chưa kiểm tra dùng chung các chương, Cổng 2 của sinh viên, quy ước giảng viên và duyệt nhóm. Việc thêm test không chứng minh được toàn bộ hàm đúng với mọi dữ liệu hoặc đã tuân thủ trình tự ban đầu. Các log kế thừa không được xác minh độc lập.


## Đối chiếu snapshot nhóm (13/12/2026)
Đã đọc mathml.py và Flow chính thức của snapshot, bổ sung hợp đồng bản sao, docstring và scanner; không đổi công thức 5 bài. Hai lỗi thu thập test Ch3 (trùng basename và UTF-16) đã khắc phục. 8 ca tích hợp với Ch1, Ch5 kiểm chứng trên API thật. 299 test riêng Ch3 pass; 479 toàn repo khi loại pilot. Pilot chạy riêng 7 pass nhưng chạy chung lỗi import. Không xem đó là kết quả toàn repo sạch. Các trạng thái thiếu mathml.py ở phần trước là lịch sử. Hạn chế: chưa xác nhận đề với Trung, Cổng 2, duyệt chung, PEP8 toàn bộ và commit cập nhật; không bịa lại quá trình vibe coding từng hàm. Chi tiết: FLOW_EXECUTION.md, PROMPT_LOG.md, evidence/team3_*.txt.


## 13/12/2026 – Đối chiếu requirements và Chương 4

Đọc snapshot mới cùng ZIP Ch5, `requirements.txt`, RULES, README/spec/prompt log và mã/test Ch4. Tham khảo cách Ch4 có chương trình chạy ví dụ và log kết quả; bổ sung demo 5 bài (`scripts/run_examples_ch3.py`) và `TEST_RESULT.md` cho Ch3, không thêm bài xác suất vào Ch3. NumPy/SciPy/SymPy/Matplotlib/pytest đã có; `scikit-learn>=1.4` được đề xuất bổ sung cho Oracle Ch4. Python 3.10+ theo Flow, khuyến nghị 3.13.x đã kiểm thử. Không pin cứng môi trường của mọi thành viên. Ch3 299 pass; repo trừ Ch4/pilot 542 pass, Ch4 riêng 31 pass, pilot riêng 7 pass. Lệnh gốc vẫn 5 lỗi thu thập Ch4/pilot. Giữ nguyên mã toán học, API và tests. Xem TEST_RESULT.md và evidence/requirements_*.txt. Không tự xác nhận Cổng 2 hoặc nghiệm thu toàn repo.
