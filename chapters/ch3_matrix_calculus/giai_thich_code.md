# Giải thích mã Chương 3 (để tự học và vấn đáp – Cổng 2)

> Đọc từng mục, đóng file lại, rồi tự giải thích bằng lời của mình. Không giải thích được = chưa qua Cổng 2.
> Quy ước lớp: ∇f của f: ℝⁿ→ℝᵐ là ma trận **n×m** (hàng = biến, cột = hàm).

## `numerical.py`
| Hàm | Công thức | Điểm cần nói được |
|---|---|---|
| `numerical_gradient` | central: [f(x+δeᵢ) − f(x−δeᵢ)]/(2δ); forward: [f(x+δeᵢ) − f(x)]/δ | Vì sao làm việc trên **bản sao** `base.copy()` (không sửa x của người gọi, và f có sửa đối số cũng không làm hỏng kết quả). Vì sao `scalar_value` kiểm output vô hướng hữu hạn (f trả int vẫn chạy). `np.ndindex` duyệt từng phần tử nên biến ma trận cũng dùng được. |
| `numerical_jacobian` | hàng i = [f(x+δeᵢ) − f(x−δeᵢ)]/(2δ) | Kết quả n×m: hàng i là đạo hàm theo xᵢ của **toàn bộ** vector đầu ra. |
| `numerical_hessian` | [f(++) − f(+−) − f(−+) + f(−−)]/(4δ²) | Mặc định δ=1e-4 lớn hơn vì chia cho δ² nên sai số làm tròn nở ra ~ε/δ². Chỉ tính nửa trên rồi lấy đối xứng. |

**Tự hỏi:** đổi `2.0 * delta` thành `delta` thì kết quả sai bao nhiêu lần? (gấp đôi – test bắt được.)

## `chain_product.py`
- `chain_rule`: ∇ₓg(f(x)) = ∇ₓf @ ∇_f g. Kiểm tra `A.shape[1] == B.shape[0]`; đảo thứ tự lệch chiều ⇒ `ValueError`.
- `product_rule`: ∇(fᵀg) = ∇f·g + ∇g·f; `Gf @ g + Gg @ f` ra vector (n,).
**Tự hỏi:** vì sao ∇f ở đây là chuyển vị của Jacobian sách khác, và nếu dùng Jacobian thì thứ tự nhân đổi thế nào? (đảo thành J_g · J_f.)

## `derivative_table.py` (mỗi hàm = một dòng công thức)
`a` · `Aᵀ` · `(A+Aᵀ)x` · `2Aᵀ(Ax−b)` · `Aᵀ` · `(A+Aᵀ)X` · `abᵀ` · `2X` · cofactor.
- `(A+Aᵀ)x` thay vì `2Ax`: khác nhau khi A không đối xứng (có test).
- `cofactor_matrix`: Cᵢⱼ = (−1)^(i+j) det(Mᵢⱼ) với Mᵢⱼ bỏ hàng i, cột j. `grad_det` = cofactor vì ∇det X = det(X)·X⁻ᵀ, và cofactor vẫn xác định khi X suy biến. Trường hợp 1×1 trả [[1]].

## `_linalg.py`
- `det_gauss`: khử Gauss có chọn pivot lớn nhất (`argmax`), mỗi lần đổi hàng đổi dấu; det = ± tích pivot; pivot bằng 0 ⇒ trả 0.0. Không dùng dung sai giải hệ để làm mất định thức nhỏ khác 0.
- `solve_gauss`: giữ ngưỡng pivot tương đối 1e-12 × max |A|; khử xuôi rồi **thế ngược** từ hàng cuối. **Tự hỏi:** vì sao cần chọn pivot lớn nhất? (tránh chia cho số rất nhỏ ⇒ mất chính xác; test `[[0,1],[1,0]]` bắt buộc đổi hàng.)

## `ridge.py`
- Loss `‖Xw−y‖² + λ‖w‖²`, grad `2Xᵀ(Xw−y) + 2λw`, Hessian `2XᵀX + 2λI` (không phụ thuộc w).
- `is_positive_definite`: Sylvester = mọi định thức con chính trên-trái > ngưỡng số học sau chuẩn hóa H (có kiểm đối xứng).
- `ridge_solve`: đặt grad = 0 ⇒ (XᵀX + λI)w = Xᵀy.

## `taylor.py`
- T₁(x) = f(x₀) + ∇fᵀh; T₂ = T₁ + ½ hᵀHh, h = x − x₀. Chú ý hệ số ½ (đột biến "quên ½" bị test bắt).
- `convergence_order`: hệ số góc tự tính bằng tổng tích độ lệch chia tổng bình phương độ lệch của log₁₀(r) ⇒ bậc hội tụ (2 và 3).

## Cách chạy lại mọi thứ
```bash
pip install -r requirements.txt
pytest chapters/ch3_matrix_calculus/tests -v
python chapters/ch3_matrix_calculus/scripts/make_figures.py
```

## Kiểm tra mới
`_validation.py` chuẩn hóa số thực hữu hạn và shape trước phép toán; Taylor kiểm shape trước phép trừ, không để NumPy tự broadcast sai. Tự giải thích vì sao ngưỡng pivot tuyệt đối 1e-12 không phù hợp khi cả ma trận có độ lớn 1e-15.


## Rà soát 13/12/2026 (câu hỏi tự kiểm tra, sinh viên tự trả lời)
- Bài 1–2: Nếu f trả cùng mảng buffer mỗi lần gọi, vì sao phải sao chép fp trước khi tính fm? Vì sao số bước δ phải là vô hướng?
- Bài 3: Hãy tính tay det diag(1,10⁻¹³) và cofactor diag(1,1,10⁻¹³). Vì sao dung sai dùng để từ chối giải hệ không được áp dụng máy móc cho định thức? Vì sao chia cho max |v| giúp tính chuẩn ổn định hơn?
- Bài 4: Tự nêu shape của X, y, w và H; vì sao w=None không hợp lệ khi tính loss và gradient?
- Bài 5: Tự lập đa thức Taylor của hàm bậc hai tại tâm bất kỳ; giải thích vì sao Taylor bậc 2 khớp chính xác về đại số.
- Helper: phân biệt kiểm tra dữ liệu hữu hạn, kiểm shape và việc sao chép để bảo vệ dữ liệu người gọi.

Đây là câu hỏi ôn tập, không phải minh chứng sinh viên đã tự giải thích. Cổng 2 chỉ tick sau khi người làm thực sự trả lời được.


## Tự giải thích bổ sung (Cổng 2 chưa xác nhận)
1. Vì sao finite_array cần copy=True? Nếu np.asarray giữ chung vùng nhớ, thay đổi đầu ra có thể đổi mảng gốc; bản sao cắt liên hệ đó.
2. Với Ridge, tại sao H/2 dùng được cho hệ phương trình Ch1? Đặt gradient bằng 0 và chia 2, thu (XᵀX+λI)w=Xᵀy. So với `solve_linear_system` và oracle NumPy trong test tích hợp.
3. Vì sao chiếu đa giác liên quan Ch3? Đạo hàm của ||x−a||²/2 là x−a và Hessian là I, nhưng điểm tối ưu còn phải thỏa ràng buộc đa giác.
4. Vì sao 479 pass không phải toàn bộ repo pass? Pilot lỗi tên module lúc thu thập; kết quả 7 pass riêng không chứng minh lệnh chung chạy sạch.
Sinh viên tự giải thích 5 bài và các câu hỏi này bằng lời của mình; không sử dụng tài liệu này để tự đánh dấu đã vượt Cổng 2.
