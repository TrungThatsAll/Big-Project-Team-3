# Kết quả kiểm thử Chương 2

## 1. Môi trường

| Thành phần | Giá trị |
|---|---|
| OS | Windows (64-bit) |
| Python | 3.15.0rc3 |
| NumPy | 2.5.4 |
| pytest | 9.2.0 |
| Ngày chạy | 2026-12-13 |

## 2. Lệnh và kết quả

```powershell
python -m pytest chapters/ch2_vector_spaces/tests/test_ch2.py -q -p no:cacheprovider
# ............................... [100%]
# 31 passed in 0.23s
```

Log đầy đủ: `results/pytest_output.txt`.

```powershell
python chapters/ch2_vector_spaces/scripts/run_examples_ch2.py
```

4 demo chạy thành công, output lưu tại `results/examples_output.txt`.

```powershell
python chapters/ch2_vector_spaces/scripts/benchmark_ch2.py
```

Ghi `results/qr_cholesky_benchmark.csv`. PNG bị bỏ qua vì máy chưa cài `matplotlib`.

## 3. Phân rã 31 test

| Nhóm | Số test | Tên test |
|---|---:|---|
| RREF & nghịch đảo | 8 | `test_rref_manual_oracle`, `test_rref_pivots_match_matrix_rank`, `test_inverse_oracle_and_identity`, `test_inverse_rejects_singular`, `test_inverse_requires_square_and_finite`, `test_inverse_random_matches_numpy_oracle`, `test_inverse_requires_row_swap`, `test_rref_does_not_mutate_input` |
| Ánh xạ đạo hàm | 2 | `test_derivative_map_ground_truth`, `test_derivative_change_of_basis_consistent` |
| PCA & Jacobi | 10 | `test_pca_manual_1d_projection`, `test_pca_eigenvalues_match_numpy_oracle`, `test_pca_components_orthonormal_and_full_rank_reconstructs`, `test_pca_constant_data_ratio_is_zero`, `test_pca_rejects_bad_parameters`, `test_pca_transform_requires_fit_and_matching_dim`, `test_pca_does_not_mutate_input`, `test_symmetric_eigh_rejects_nonsymmetric`, `test_symmetric_eigh_manual_2x2`, `test_symmetric_eigh_random_seed_is_invariant` |
| Gram–Schmidt & QR | 5 | `test_gram_schmidt_manual_oracle`, `test_gram_schmidt_properties_and_numpy_oracle`, `test_least_squares_qr_matches_lstsq_oracle`, `test_gram_schmidt_edge_cases`, `test_gram_schmidt_does_not_mutate_input` |
| Cholesky | 5 | `test_cholesky_manual_oracle`, `test_cholesky_matches_numpy_oracle`, `test_solve_cholesky_matches_numpy_oracle`, `test_cholesky_edge_cases`, `test_cholesky_does_not_mutate_input` |
| RULES (AST) | 1 | `test_no_banned_solver_calls_in_ch2_source` |

## 4. Phương pháp oracle

- **Tính tay:** RREF, nghịch đảo, QR tam giác trên, Cholesky 2×2, PCA 1 chiều,
  trị riêng `[[1,1],[1,2]]`.
- **Bất biến toán học:** `A = QR`, `QᵀQ = I`, `R` tam giác trên, `LLᵀ = A`, `Ax = b`,
  `dim Im + dim Ker = 4`, `A' = P₂⁻¹AP₁`, `P₁P₂` khả nghịch, input không bị thay đổi.
- **Thư viện (chỉ trong test):** `np.linalg.matrix_rank`, `np.linalg.qr`,
  `np.linalg.lstsq`, `np.linalg.cholesky`, `np.linalg.solve`, `np.linalg.eigh`,
  `np.linalg.inv`.
- **Ngẫu nhiên:** `np.random.default_rng` với seed cố định (`2026`, `404`, `99`, `77`,
  `11`, `5`, `7`).

## 5. Lịch sử hồi quy

| Lần | Sự kiện |
|---|---|
| Trước sửa | `inverse_matrix([[1,2],[2,4]])` **không** ném lỗi (bug điều kiện `len(pivots) < n`). |
| Sau sửa | Điều kiện `pivots != list(range(n))`; test `test_inverse_rejects_singular` pass. |
| Lần này | Thêm Bài 2.3–2.4 và test tương ứng; bổ sung test Jacobi/nghịch đảo/đổi cơ sở; 31/31 pass. |

## 6. Ghi chú

- Test AST quét mọi `ch2_*.py` trong thư mục (trừ `test_*.py`) nên tự phủ file mới.
- Không chạy test các chương khác trong lần này; không file nào import mã Chương 2
  ngoài `ch6_mle_map.py` (đã được chạy trong `test_ch6.py`).
