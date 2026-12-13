# Bảng truy vết oracle theo hàm – rà soát 13/12/2026

Bảng này cập nhật theo Flow và `mathml.py` trong snapshot `Big-Project-Team-3-main.zip` đã nhận. Tên test dưới đây là test thực thi; một ca có thể kiểm nhiều hàm, không tính là nhiều ca pytest riêng. Tất cả oracle độc lập nêu trong bảng nằm ở `tests/`. Các test cũ so sánh chéo hàm trong chương chỉ là bổ trợ, không phải nguồn oracle độc lập duy nhất.

| Bài | Hàm / nhóm hàm | Oracle độc lập và test |
|---|---|---|
| 1 | `numerical_gradient`, `numerical_hessian`, `numerical_jacobian` | Đa thức bậc hai và vector 2 thành phần có đạo hàm đóng; `test_review_oracles.py::test_bai1_independent_numerical` (2 thường, 1 singleton, 1 điểm 0, 1 seed). `test_ch3_numerical.py` có tính tay, SymPy, biên. `test_review_regressions.py` có buffer và delta sai. |
| 1 | `f1`, `grad_f1`, `hess_f1` | SymPy công thức Bài 1; `test_audit_ch3.py::test_examples_symbolic` (5 điểm), `test_review_regressions.py::test_example_contract` (sai shape, NaN). |
| 2 | `chain_rule`, `product_rule` | SymPy đạo hàm trực tiếp hợp thành và tích vô hướng, không sử dụng công thức đang kiểm để tạo expected; `test_review_oracles.py::test_bai2_independent_chain_and_product` (5 ca), `test_chain_product.py` (tính tay, hồi quy, shape). |
| 2 | `f2a`, `grad_f2a`, `g2a`, `grad_g2a`, `f2b`, `grad_f2b`, `g2b`, `grad_g2b` | SymPy giá trị và Jacobian chuyển vị; `test_audit_ch3.py::test_examples_symbolic`, `test_review_regressions.py::test_example_contract`. |
| 3 | `grad_a_dot_x`, `grad_Ax`, `grad_quadratic_form`, `grad_sq_residual`, `grad_trace_AX`, `grad_trace_XtAX`, `grad_aXb`, `grad_frobenius_sq`, `grad_det` | SymPy đạo hàm ký hiệu; `test_audit_ch3.py::test_table_symbolic` (5 bộ cho mỗi hàm: normal, rectangular, singleton, zero, random). `test_derivative_table.py` bổ trợ bằng sai phân số/shape. |
| 3 | `cofactor_matrix` | SymPy đạo hàm det; cùng `test_table_symbolic` với kind=8 (5 bộ); `test_cofactor_small_nonzero_minor` dùng SymPy cofactor số hữu tỉ. |
| 3 | `error_vs_delta` | Sai số tiến chính xác về đại số với hàm bậc hai: δ·‖a‖/‖∇f‖, trung tâm =0; `test_review_oracles.py::test_bai3_independent_error_curve` (5 ca); `test_error_vs_delta.py` kiểm đồ thị; hồi quy thang số cực nhỏ/lớn. |
| 4 | `ridge_loss`, `ridge_grad`, `ridge_hessian`, `ridge_solve` | SymPy biểu thức mất mát, đạo hàm; nghiệm `np.linalg.lstsq` trên hệ mở rộng; `test_review_oracles.py::test_bai4_independent_ridge` (5 ca gồm singleton, λ=0, seed); `test_audit_ch3.py::test_ridge_independent`, `test_ridge.py`. |
| 3–4 | `det_gauss`, `solve_gauss` | NumPy det/solve; `test_review_oracles.py::test_bai4_independent_gauss` (2 thường, 1×1, suy biến, seed); thêm hồi quy pivot nhỏ khác 0 và scale. |
| 4 | `is_positive_definite` | NumPy eigvalsh trên ma trận đối xứng; `test_review_oracles.py::test_bai4_independent_pd` (5 ca); `test_ridge.py`, `test_audit_ch3.py` có ma trận suy biến và scale. Ngưỡng số học giữ nguyên, gần suy biến có thể bị từ chối. |
| 5 | `taylor1`, `taylor2` và callable `t1`, `t2` trả về | Với đa thức bậc hai, T2 = đa thức; T1 thiếu Σaᵢhᵢ²; `test_review_oracles.py::test_bai5_independent_taylor` (5 ca); `test_taylor.py` giá trị tay, hội tụ, tâm và shape. |
| 5 | `convergence_order` | Lũy thừa errors=3rᵖ, hệ số góc p; `test_review_oracles.py::test_bai5_independent_convergence_order` (5 ca); `test_taylor.py` thêm input sai. |
| 5 | `f5`, `grad_f5`, `hess_f5` | SymPy exp(x)cos(y); `test_audit_ch3.py::test_examples_symbolic`, `test_review_regressions.py::test_example_contract`. |
| Chung | `_validation.finite_array`, `scalar_value`; `numerical._check_delta`, `_check_point`; `_linalg._as_square`; `chain_product._mat`; `derivative_table._vec`, `_mat`; `examples._point`; `ridge._check`; `taylor._center`; `analysis_tools._norm2` | Hợp đồng dữ liệu thực hữu hạn/shape/kiểu; oracle mảng float64, số vô hướng, math.hypot, kiểm bản sao; `test_review_oracles.py::test_validation_helpers` (5 ca), `test_validation_helpers_reject_nonfinite` (NaN, Inf). `_norm2` có hồi quy giá trị rất lớn/nhỏ. |

Helper lồng `val` trong Hessian được kiểm gián tiếp bằng oracle Hessian (không phải API độc lập); callable `t1`, `t2` được gọi trực tiếp trong test. Các lambda chỉ là callback cho bài minh họa, kiểm qua hàm gọi.

## Cổng chấp nhận

- [x] Giữ nguyên bộ 161 test; 67 ca hồi quy viết trước khi sửa nhóm hàm.
- [x] Có 47 ca audit bổ sung đối chiếu theo bảng trên; tổng 275 pass trên ZIP rà soát.
- [x] Scanner AST hàm cấm trong bộ test hiện có pass; không chứng minh mọi cách gọi động.
- [x] Đã đọc và đối chiếu API, thư viện trong Flow và mathml.py của snapshot; quy ước Jacobian còn cần nhóm xác nhận.
- [ ] Đánh giá đầy đủ DoD theo từng hàm với quy tắc chính thức của nhóm và đề gốc; sinh viên giải thích Cổng 2.
- [ ] Đã test snapshot; toàn repo còn lỗi pilot, chưa xác nhận trên GitHub live và chưa có xác nhận Trung.

Không dùng số lượng test như tiêu chí duy nhất để kết luận đã xong.


## Bổ sung sau khi đọc Flow nhóm
- `test_team3_contract.py`: 5 ca oracle về bản sao float64; test AST 10 file nguồn (không phải oracle toán), 4 section docstring và type hints.
- `test_team3_integration.py`: 4 ca Ridge kết hợp Ch1 và `mathml.check_quadratic_convexity`, 4 ca hàm mục tiêu chiếu đa giác của mathml, so với oracle NumPy/công thức tay. Không tính các test này là bằng chứng toàn bộ các chương đã dùng API Ch3 trong mã chính.
- `test_no_banned_calls.py`: thêm ca scanner nhận diện autograd (cấm rõ trong RULES của nhóm).
- 299 test Ch3 trên snapshot. Phân loại 2 chuẩn/2 biên/1 seed riêng từng helper và ngoại lệ dung sai cần sinh viên/Trung nghiệm thu, không đánh dấu đạt thay.
