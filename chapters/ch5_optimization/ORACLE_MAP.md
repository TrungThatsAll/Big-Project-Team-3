# Oracle map

| Hàm / nhóm | Oracle độc lập | Test |
|---|---|---|
| solve_transportation_lp | tính tay 64000, 2600; bảo toàn cung cầu | chapters/ch5_optimization/tests/test_ch5_legacy.py + regression |
| verify_halfspace_convexity | tổ hợp lồi và tích vô hướng tính tay | test_ch5.py + regression NaN |
| check_quadratic_convexity, _det_basic (gián tiếp) | eigenvalsh, định thức con, PSD singular/indefinite | test_ch5.py + regression + Ch3 integration |
| solve_cutting_stock_milp | số thanh tính tay, scipy MILP độc lập trên mẫu nhỏ seed 2026 | test_ch5.py + regression |
| polygon_to_halfspaces, closest_point_on_convex_polygon | hình chiếu cạnh/đỉnh, tất cả đỉnh khả thi, hình học tính tay | test_ch5.py + regression + Ch3 integration |
| sampled_jensen, hessian_convexity | 6 hàm có phân loại giải tích, trị riêng 4 của 2x² | extensions |
| transportation_standard_form, basic_lp | Ax=b và nghiệm tính tay (2,2) | extensions |
| regression_loss | loss tính tay và bảo toàn bản sao | extensions |
| gradient_descent | nghiệm quadratic tính tay, scipy minimize oracle, lstsq ML | extensions |
| newton | nghiệm quadratic, giảm loss, Hessian sai và indefinite | extensions |
| equality_quadratic | nghiệm KKT tính tay và điều kiện dừng | extensions |
| closest_polyhedron_cvxopt | điểm chiếu hộp tính tay; shape/NaN | extensions; backend test SKIPPED nếu thiếu CVXOPT |
| root mathml bridge | đồng nhất object legacy, PSD, pilot 11, GD nghiệm 2 | regression subprocess |

Hàm phụ của optimizer được kiểm qua test public; chưa chứng minh đủ 2 chuẩn + 2 biên + 1 random cho từng hàm riêng theo checklist nhóm. Không đánh dấu toàn bộ DoD đã đạt.

CVXOPT bổ sung: 3 nghiệm chiếu lên hộp tính tay; 1 nghiệm đa giác đối chiếu thuật toán hình học và nghiệm đỉnh (6,4). Strict gate yêu cầu import thật.

Portable QP: 5 điểm chiếu hộp (np.clip), đa giác hình học, nửa không gian không bị chặn, miền vô nghiệm, lỗi input và test fallback/strict (`test_ch5_portable.py`). Không tính test fallback là test CVXOPT.
