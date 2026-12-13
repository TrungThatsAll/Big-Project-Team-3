# Kết quả kiểm thử Chương 6

## 1. Môi trường

| Thành phần | Giá trị |
|---|---|
| OS | Windows (64-bit) |
| Python | 3.15.0rc3 |
| NumPy | 2.5.4 |
| SciPy | 1.18.1 |
| pytest | 9.2.0 |
| Ngày chạy | 2026-12-13 |

## 2. Lệnh và kết quả

```powershell
python -m pytest chapters/ch6_estimation/tests/test_ch6.py -q -p no:cacheprovider
# ................................ [100%]
# 32 passed in 1.64s
```

Log đầy đủ: `results/pytest_output.txt`.

```powershell
python chapters/ch6_estimation/scripts/run_examples_ch6.py
```

4 demo chạy thành công, output lưu tại `results/examples_output.txt`.

```powershell
python chapters/ch6_estimation/scripts/experiment_ch6.py
```

Ghi `results/poisson_coverage.csv`. PNG bị bỏ qua vì máy chưa cài `matplotlib`.

## 3. Phân rã 32 test

| Nhóm | Số test | Tên test |
|---|---:|---|
| 6.1 Đặc trưng mẫu & CI | 9 | `test_sample_moments_manual_oracle`, `test_sample_variance_matches_numpy_oracle`, `test_sample_moments_n2`, `test_confidence_interval_matches_scipy_oracle`, `test_confidence_interval_rejects_bad_input`, `test_coverage_is_reproducible_and_near_nominal`, `test_coverage_n100_is_tight`, `test_coverage_rejects_bad_parameters`, `test_estimation_does_not_mutate_input` |
| 6.2A Gaussian classifier | 6 | `test_gaussian_classifier_manual_mle`, `test_gaussian_classifier_predictions_and_probabilities`, `test_gaussian_classifier_keeps_string_labels`, `test_gaussian_classifier_refit_resets_state`, `test_gaussian_classifier_singular_covariance`, `test_gaussian_classifier_validation` |
| 6.2B Ridge (MAP) | 6 | `test_ridge_matches_solve_oracle`, `test_ridge_large_alpha_shrinks_weights`, `test_ridge_rejects_invalid_alpha`, `test_ridge_alpha_zero_singular_raises`, `test_ridge_predict_validation`, `test_ridge_does_not_mutate_input` |
| 6.3 Poisson MLE | 5 | `test_poisson_mle_manual_oracle`, `test_poisson_mle_matches_numpy_oracle`, `test_poisson_wald_ci_matches_formula_oracle`, `test_poisson_rejects_bad_samples`, `test_poisson_does_not_mutate_input` |
| 6.4 Bernoulli MAP | 5 | `test_bernoulli_map_manual_oracle`, `test_bernoulli_credible_interval_matches_beta_oracle`, `test_bernoulli_map_boundary_modes`, `test_bernoulli_validation`, `test_bernoulli_does_not_mutate_input` |
| RULES (AST) | 1 | `test_no_banned_solver_calls_in_ch6_source` |

## 4. Phương pháp oracle

- **Tính tay:** `X̄`, `S'²`, CI với `t`, `λ̂`, Fisher, CI Wald, MAP Bernoulli, Beta(3,2).
- **Bất biến xác suất:** hàng xác suất tổng 1, độ phủ Monte Carlo quanh mức danh nghĩa,
  cùng seed cho cùng kết quả, `α` lớn làm `ŵ` co về 0.
- **Thư viện (chỉ trong test):** `np.var(ddof=1)`, `np.mean`, `np.linalg.solve`,
  `scipy.stats.t.interval`, `scipy.stats.beta.interval`.
- **Ngẫu nhiên:** `np.random.default_rng` với seed cố định (`3`, `7`, `42`, `123`, `2026`, `21`).

## 5. Lịch sử hồi quy

| Lần | Sự kiện |
|---|---|
| Bản nháp | `ch6_confidence_interval` truy cập `x.ndim` trước khi chuẩn hoá → `AttributeError` với list; đã sửa. |
| Ridge | Điều kiện suy biến `len(pivots) < d` → đổi thành `pivots != list(range(d))`. |
| Lần này | Thêm Bài 6.3–6.4 và test; bổ sung test `n=2` và độ phủ `n=100`; 32/32 pass. |

## 6. Ghi chú

- Test AST quét mọi `ch6_*.py` (trừ `test_*.py`) và chặn các chuỗi cấm của RULES.
- `ch6_mle_map.py` import `rref_and_pivots` từ `ch2_polynomial_derivative`; chạy test từ
  gốc repo (pytest tự thêm thư mục test vào `sys.path`).
- Không chạy test các chương khác trong lần này.
