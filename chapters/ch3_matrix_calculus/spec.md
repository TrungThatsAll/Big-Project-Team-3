# Spec – Chương 3: Giải tích ma trận

> Đây là **Bước 1–2 của flow** (đặc tả + chốt oracle). Mọi đáp án "tính tay" bên dưới đã được
> đối chiếu bằng SymPy/NumPy trước khi ghi vào đây. Đây là đặc tả kế thừa từ gói cũ; tình trạng duyệt của Trung chưa được xác nhận.

## 0. Quy ước chung (cả 5 bài)

**Quy ước bố trí đạo hàm – theo bài giảng của lớp (denominator layout):**
- f: ℝⁿ → ℝ  ⇒ ∇f(x) là vector cột n×1 (hoặc mảng shape `(n,)`), Hessian ∇²f(x) là n×n đối xứng.
- f: ℝⁿ → ℝᵐ ⇒ ∇f(x) là ma trận **n×m**, cột j là gradient của f_j.
  (= **chuyển vị** của ma trận Jacobian kiểu "hàng = đầu ra" thường gặp ở sách khác.)
- f: ℝᵐˣⁿ → ℝ ⇒ ∇ₓf(X) là ma trận m×n cùng shape với X.
- Quy tắc tích: ∇(f(x)ᵀ g(x)) = ∇f·g + ∇g·f.   Quy tắc chuỗi: ∇ₓ g(f(x)) = ∇ₓf · ∇_f g.
  (thứ tự nhân **không** giao hoán).

**Kỹ thuật:** Python 3.10+, `np.float64`, type hint + docstring (công thức + độ phức tạp),
không sửa mảng đầu vào, đầu vào sai shape → `ValueError`.
**Mã nằm ở** `src/ch3calc/` (package, import: `from ch3calc import numerical_gradient`). Test tự động quét hàm cấm: `tests/test_no_banned_calls.py`.
**Cấm trong `src/`:** `scipy`, `sympy`, `sklearn`, `torch`, `jax`, `np.gradient`, `np.linalg.*` (trừ khi spec chỗ đó cho phép).
NumPy cơ bản được dùng trong mã; SymPy/SciPy và các hàm NumPy bị cấm chỉ dùng làm oracle trong `tests/`.
**Ngưỡng:** sai số tương đối gradient giải tích vs số < 1e-6 (sai phân trung tâm, δ = 1e-5); `atol=1e-8` cho đối chiếu đóng.

## 1. Các hàm cần cài (API – giữ nguyên tên để Chương 5, 6 dùng lại)

| Hàm | Mô tả |
|---|---|
| `numerical_gradient(f, x, delta=1e-5, method="central")` | f: ℝⁿ→ℝ; `method` ∈ {`"central"`, `"forward"`}; x là mảng **bất kỳ shape** (cả biến ma trận), kết quả **cùng shape** với x |
| `numerical_jacobian(f, x, delta=1e-5)` | f: ℝⁿ→ℝᵐ; trả mảng `(n, m)` theo quy ước lớp |
| `numerical_hessian(f, x, delta=1e-4)` | f: ℝⁿ→ℝ; trả mảng `(n, n)` đối xứng |
| `grad_*` (bảng ở Bài 3) | Công thức giải tích của từng hàm |
| `taylor1(f, grad, x0)`, `taylor2(f, grad, hess, x0)` | Trả callable xấp xỉ Taylor bậc 1, 2 |

Công thức: ∂f/∂xᵢ ≈ [f(x+δeᵢ) − f(x−δeᵢ)]/(2δ) (sai số O(δ²)); sai phân tiến [f(x+δeᵢ) − f(x)]/δ (sai số O(δ)).
Biên: n=1; x chứa 0; f trả về `int`; `delta<=0`; `x` rỗng hoặc vô hướng; riêng Jacobian/Hessian yêu cầu mảng 1 chiều.

---

## Bài 1 – Gradient và Hessian của hàm bậc hai 3 biến *(cơ bản)*

**Đề:** f(x₁,x₂,x₃) = x₁² + 2x₁x₂ + 3x₂² − x₂x₃ + x₃².
Tính ∇f, ∇²f; kiểm tra bằng `numerical_gradient`/`numerical_hessian`; kết luận tính xác định dương của Hessian.
*(Điểm xuất phát từ bài giảng, dùng làm test hồi quy: VD7 f = x₁² − 2x₁x₂ + 2x₂² → ∇f = (2x₁−2x₂, 4x₂−2x₁), H = [[2,−2],[−2,4]].)*

**Logic giải (tay):**
∇f = (2x₁+2x₂, 2x₁+6x₂−x₃, −x₂+2x₃)ᵀ. Hessian là hằng:
H = [[2,2,0],[2,6,−1],[0,−1,2]]. Các định thức con chính: 2, 8, 14 > 0 ⇒ **xác định dương** (Sylvester).
Trị riêng ≈ 1, 2, 7 (đều > 0) ⇒ f lồi chặt.

**Oracle:** tại x=(1,2,3): ∇f = (6, 11, 4). H như trên. SymPy: `sp.hessian`.
**Test thường:** gradient tại (1,2,3); Hessian. **Biên:** n=1 (f=x²); x=0; f trả `int`; `delta<=0 → ValueError`.
**Kiểm chứng thêm:** central chính xác hơn forward (so sai số ở δ=1e-5).
**AI hay sai ở đây:** quên hệ số 2 ở số hạng chéo x₁x₂; Hessian số không đối xứng.
**Xong khi:** DoD trong `flow/checklist.md`; tự giải thích được vì sao dùng sai phân trung tâm thay vì tiến.

---

## Bài 2 – Quy tắc tích và quy tắc chuỗi *(cơ bản)*

**Đề 2a (quy tắc chuỗi):** f: ℝ³→ℝ³, f(x,y,z) = (xy, y+z, z); g: ℝ³→ℝ², g(u,v,w) = (u+w, v·w).
Tính ∇ₓ(g∘f)(x) bằng quy tắc chuỗi, đối chiếu tính trực tiếp.
**Đề 2b (quy tắc tích):** f(x,y)=(x², xy), g(x,y)=(y, x+y). Tính ∇(f(x)ᵀg(x)) bằng quy tắc tích, đối chiếu tính trực tiếp.
*(Điểm xuất phát từ bài giảng: VD10, VD11 – dùng làm test hồi quy; bài trên là biến thể.)*

**Logic giải (tay, quy ước lớp):**
2a: ∇ₓf = [[y,0,0],[x,1,0],[0,1,1]] (3×3);  ∇_f g = [[1,0],[0,w],[1,v]] → thay (u,v,w)=f: [[1,0],[0,z],[1,y+z]] (3×2).
∇ₓ(g∘f) = ∇ₓf · ∇_f g = **[[y,0],[x,z],[1,y+2z]]** (3×2). Trực tiếp: g∘f = (xy+z, (y+z)z) → cùng kết quả.
Tại (1,2,3): [[2,0],[1,3],[1,8]].
2b: ∇f=[[2x,y],[0,x]], ∇g=[[0,1],[1,1]]; kết quả ∇(fᵀg) = (4xy+y², 2x²+2xy)ᵀ; tại (1,2): (12, 6).

**Oracle:** tính tay + `numerical_jacobian` + SymPy `Matrix.jacobian(...).T`.
**Test biên:** đổi thứ tự nhân ma trận phải cho kết quả sai/khác shape (test "không giao hoán"); x chứa 0; hàm hằng.
**Câu hỏi phản biện:** vì sao quy tắc tích/chuỗi cho hàm ma trận không giao hoán các thừa số?
**AI hay sai ở đây:** trả ma trận **chuyển vị** (shape 2×3 thay vì 3×2) vì dùng quy ước Jacobian của sách khác; đảo thứ tự nhân.

---

## Bài 3 – Bảng đạo hàm 9 hàm + khảo sát sai số theo δ *(cơ bản)*

**Đề:** Cài đạo hàm giải tích và kiểm bằng đạo hàm số cho 9 hàm (A, a, b, x, X cho trước, dữ liệu ngẫu nhiên seed cố định):

| # | Hàm | Đạo hàm giải tích (quy ước lớp) |
|---|---|---|
| 1 | aᵀx | a |
| 2 | Ax (ℝⁿ→ℝᵐ) | Aᵀ  (n×m) |
| 3 | xᵀAx | (A + Aᵀ)x |
| 4 | ‖Ax − b‖² | 2Aᵀ(Ax − b) |
| 5 | trace(AX) | Aᵀ |
| 6 | trace(XᵀAX) | (A + Aᵀ)X |
| 7 | aᵀXb | abᵀ |
| 8 | ‖X‖_F² | 2X |
| 9 | det X | det(X)·X⁻ᵀ  (ma trận phần phụ đại số) |

**Khảo sát sai số:** dùng hàm **không phải bậc hai**, f(x) = Σᵢ eˣⁱ·sin(xᵢ), ∇f = eˣ(sin x + cos x) (theo từng thành phần),
x = `default_rng(1).normal(size=3)`. Vẽ log–log sai số tương đối theo δ ∈ [1e-12, 1e-1] cho sai phân tiến và trung tâm.
> Lưu ý: **không** dùng xᵀAx cho phần này – với hàm bậc hai sai phân trung tâm chính xác về mặt đại số (vẫn có sai số làm tròn trong máy),
> nên không thấy được đáy chữ V.
**Logic:** sai số cắt cụt giảm theo δ (tiến ~ δ, trung tâm ~ δ²) còn sai số làm tròn ~ ε/δ tăng khi δ quá nhỏ ⇒ đồ thị chữ V.
**Oracle (đã đo):** trung tâm: tốt nhất tại δ ≈ 1e-5 (lưới 10 lần) hay 3e-6 (lưới nửa bậc), sai số ≈ 1e-11 (ở δ=1e-1 là ≈ 1e-3, ở δ=1e-12 là ≈ 6e-5);
tiến: tốt nhất tại δ = 1e-8, sai số ≈ 6e-9; độ dốc nhánh phải: tiến ≈ 1, trung tâm ≈ 2.
**Oracle:** đạo hàm số + SymPy (cho X nhỏ 2×2/3×3); riêng #9 so với `det(X)*inv(X).T` trong `tests/` (được dùng `np.linalg` ở test).
**Biên:** A không đối xứng (để thấy (A+Aᵀ) ≠ 2A); X suy biến cho #9 (X⁻¹ không tồn tại → phải dùng ma trận phụ đại số hoặc báo lỗi rõ); shape sai → `ValueError`.
**Câu hỏi phản biện:** vì sao δ quá nhỏ làm sai số tăng lại? AI có nhầm gradient dạng cột/dạng hàng không?
**AI hay sai ở đây:** gradient xᵀAx = 2Ax (chỉ đúng khi A đối xứng); thiếu/thừa chuyển vị ở #2, #5, #7.

---

## Bài 4 – Hàm mất mát hồi quy ridge *(ứng dụng ML)*

**Đề:** L(w) = ‖Xw − y‖² + λ‖w‖², với
X = [[1,1],[1,2],[1,3],[1,4]] (cột 1 là hằng số), y = (2,3,5,7)ᵀ, λ = 0.1.
Tính ∇L, ∇²L; xác nhận Hessian xác định dương bằng công cụ Chương 2 (Sylvester/trị riêng); tìm w* khi ∇L = 0 và đối chiếu.

**Logic giải (tay):**
∇L(w) = 2Xᵀ(Xw − y) + 2λw;  ∇²L = 2XᵀX + 2λI.
XᵀX = [[4,10],[10,30]] ⇒ ∇²L = [[8.2, 20],[20, 60.2]]; det = 93.64 > 0 và 8.2 > 0 ⇒ **xác định dương**
(trị riêng ≈ 1.398, 67.002) ⇒ L lồi chặt, có cực tiểu toàn cục duy nhất.
w* = (XᵀX + λI)⁻¹Xᵀy ≈ **(0.07262, 1.67023)**.

**Oracle (đã kiểm):**
- w=(0,0): ∇L = (−34, −102).   - w=(1, 0.5): ∇L = (−15.8, −51.9).
- Gradient giải tích vs `numerical_gradient` sai số < 1e-6.
- `np.linalg.solve(XtX + λI, Xty)` (chỉ trong test) khớp w*; ∇L(w*) ≈ 0.
**Biên:** λ=0 và X cột phụ thuộc → Hessian suy biến (không xác định dương, báo rõ); X chỉ 1 mẫu; shape lệch (X, y).
**Câu hỏi phản biện:** vì sao λ>0 luôn làm Hessian xác định dương? Hồi quy ridge liên hệ MAP thế nào (Chương 6)?
**AI hay sai ở đây:** quên hệ số 2; quên số hạng 2λw; chia cho n khi đề không chia.

---

## Bài 5 – Khai triển Taylor của hàm hai biến *(cơ bản / phân tích)*

**Đề:** f(x,y) = eˣ cos y tại tâm (0,0). Lập Taylor bậc 1 và bậc 2, vẽ sai số khi điểm tiến gần tâm.
Công thức: f(a+h) ≈ f(a) + ∇f(a)ᵀh + ½hᵀ∇²f(a)h.

**Logic giải (tay):** f(0,0)=1; ∇f=(eˣcos y, −eˣsin y) = (1,0); H = [[1,0],[0,−1]] tại (0,0).
Bậc 1: T₁ = 1 + x. Bậc 2: T₂ = 1 + x + (x² − y²)/2.
**Oracle (đã kiểm):** dọc hướng (0.6, 0.8), điểm = r·(0.6, 0.8):

| r | \|f − T₁\| | \|f − T₂\| |
|---|---|---|
| 0.4 | 3.33e-2 | 1.09e-2 |
| 0.2 | 6.90e-3 | 1.30e-3 |
| 0.1 | 1.56e-3 | 1.60e-4 |
| 0.05 | 3.70e-4 | 1.97e-5 |

Khi r giảm một nửa: sai số bậc 1 giảm ~4 lần (∝ r²), bậc 2 giảm ~8 lần (∝ r³) ⇒ độ dốc log–log ≈ 2 và 3.
**Biên:** h = 0 (sai số 0); hàm tuyến tính (T₁ chính xác); dùng Hessian số thay giải tích vẫn đạt độ chính xác tương tự.
**AI hay sai ở đây:** quên hệ số ½; viết hᵀHh sai thứ tự; dùng độ dốc kỳ vọng sai (kỳ vọng 2 và 3).

---

## 2. Trạng thái
Bản spec này đã có **mã + test** (161 test chương pass ngày 10/12/2026). Nếu Trung đổi đề thì sửa spec trước, rồi chạy lại flow từ Bước 2.

## 3. Tiêu chí xong của cả chương (tổng hợp)
- [ ] 5 bài có spec + oracle (file này) và đã được duyệt.
- [ ] Mỗi hàm tick đủ `flow/checklist.md`; `pytest` pass 100%.
- [ ] Gradient giải tích vs số < 1e-6 cho mọi hàm ở Bài 3.
- [ ] `prompts.md`: ≥ 2 prompt, trong đó 1 prompt AI trả lời sai/chưa tốt, có bằng chứng sửa.
- [ ] `analysis.md`: 1 trang + trả lời 3 câu phản biện của đề.
- [ ] Mỗi thành viên giải thích được từng dòng mã (vấn đáp: sai ⇒ trừ 50%).

## 4. Bổ sung hợp đồng kiểm chứng (10/12/2026)
- Dữ liệu số thực, không rỗng, hữu hạn; dữ liệu hoặc output callback sai kiểu/shape/NaN/Inf bị từ chối bằng ValueError. Jacobian yêu cầu vector đầu ra có shape cố định (m,), kể cả m=1.
- Taylor kiểm tra shape trước khi trừ để không broadcasting; lưu bản sao gradient/Hessian ở tâm.
- Bộ giải hệ `solve_gauss` dùng ngưỡng pivot tương đối 1e-12 so với max |A|; rất gần suy biến vẫn có thể bị coi là suy biến. Từ bản rà soát 13/12/2026, `det_gauss` chỉ trả 0 khi pivot tính được bằng 0, không dùng ngưỡng của bộ giải hệ để làm mất định thức nhỏ khác 0; vẫn chịu sai số dấu phẩy động. Kiểm tra SPD dùng Sylvester trên H đã chuẩn hóa, ngưỡng định thức con mặc định 1e-10, đối xứng atol=1e-9 trên H chuẩn hóa. Đây là quyết định số học thực dụng, không phải chứng minh mọi ma trận SPD trong mọi thang/điều kiện.
- Bậc hội tụ dùng công thức slope bình phương tối thiểu tự cài trên log10, không gọi polyfit trong src.
- API gốc giữ nguyên; chưa có mathml.py của repo nên chưa xác nhận tương thích liên chương.


## 5. Hợp đồng hồi quy bổ sung – 13/12/2026

- `delta`, `lam`, `tol` phải là vô hướng thực hữu hạn, không phải vector một phần tử; delta > 0, lam và tol ≥ 0. Sai kiểu, shape hoặc miền → `ValueError`.
- `numerical_jacobian`: f có thể trả lại cùng một buffer ở nhiều lần gọi. Phải lưu f(x+δ) trước khi gọi f(x−δ); oracle cho f=(x²+y,xy) là [[2x,y],[1,x]]. Không đổi layout n×m.
- Các hàm ví dụ `examples.py` có input là vector 2 hoặc 3 chiều cố định, thực, hữu hạn. Hàm gradient/hessian hằng cũng kiểm input. Trả float hoặc float64 theo shape đặc tả.
- `det_gauss` và `solve_gauss` khác nhau về ngưỡng: với A=diag(1,s), s=10⁻¹³, det=s (không làm tròn thành 0); bộ giải vẫn được phép từ chối ma trận kém điều kiện theo hợp đồng cũ. Với X=diag(1,1,s), gradient det là diag(s,s,1), oracle SymPy cofactor số hữu tỉ.
- Chuẩn Euclid dùng scale=max |v|, nếu scale=0 trả 0, ngược lại scale·sqrt(Σ(v_i/scale)²). Oracle math.hypot với v=(3s,4s), s=10⁻²⁰⁰ và 10²⁰⁰. Công thức giảm underflow/overflow trung gian khi kết quả còn biểu diễn được.
- `ridge_loss` và `ridge_grad` bắt buộc có w đúng shape; w=None chỉ dành cho helper nội bộ khi giải hệ. Không đổi công thức ridge.
- Giới hạn: tính toán float64 không bảo đảm cho mọi số cực đoan hoặc ma trận kém điều kiện; SPD giữ ngưỡng Sylvester thực dụng đã mô tả. Chưa xác nhận các hợp đồng này tương thích với `mathml.py` và Flow mới của Trung.


## Cập nhật hợp đồng theo Flow và mathml.py thực tế (13/12/2026)
- Đã đọc snapshot nhóm; các ghi chú thiếu file trước đây là lịch sử. Không đổi 5 bài hoặc API công khai. Mathml.py gốc hiện là các API tối ưu, không định nghĩa gradient/Jacobian Ch3; giữ quy ước n×m trong spec (cần xác nhận từ Trung).
- `finite_array(value,name)` phải trả bản sao np.float64 độc lập; oracle so mảng gốc trước/sau khi thay đổi đầu ra. Các hàm dùng chung helper này.
- Chuẩn NumPy docstring: Parameters, Returns, Raises, Complexity; có annotation. Scanner cấm autograd theo RULES.
- Tích hợp: H=2(XᵀX+λI), rhs=−∇L(0)/2; nghiệm Ch1 giải (H/2)w=rhs, so NumPy; hàm kiểm lồi mathml cho H xác định dương thông thường. Chiếu đa giác: f=||x−a||²/2, ∇f=x−a, H=I. So vị trí chiếu với tính tay trên hình vuông.
- Dung sai: solve_gauss dùng 1e-12 tương đối; det không bỏ pivot khác 0 để giữ đạo hàm cofactor. Ngoại lệ cần nhóm duyệt theo checklist. Các ca Hessian cũ có dung sai riêng vì sai phân bậc hai; xem CHECKLIST_CH3.md.
- Kiểm thử repo: tên test_ch3_numerical.py duy nhất, log Windows UTF-8. Pilot lỗi import ngoài phạm vi Ch3; xem FLOW_EXECUTION.md.
