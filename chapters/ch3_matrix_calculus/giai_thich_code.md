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
- `det_gauss`: khử Gauss có chọn pivot lớn nhất (`argmax`), mỗi lần đổi hàng đổi dấu; det = ± tích pivot; pivot ≤ 1e-12 × max |A| ⇒ trả 0.0.
- `solve_gauss`: khử xuôi rồi **thế ngược** từ hàng cuối. **Tự hỏi:** vì sao cần chọn pivot lớn nhất? (tránh chia cho số rất nhỏ ⇒ mất chính xác; test `[[0,1],[1,0]]` bắt buộc đổi hàng.)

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
