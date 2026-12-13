# Chapter 6 – Đặc trưng mẫu & Ước lượng

Thư mục: `chapters/ch6_estimation/`. Phụ thuộc NumPy và SciPy. Chỉ dùng hàm thư viện được
`flow/RULES.md` cho phép; `t.ppf`, `beta.ppf`, `np.linalg.pinv` được phép, còn
`np.var/cov/polyfit`, `np.linalg.lstsq`, `t.interval`, `norm.fit` bị cấm trong mã nguồn.

## 1. Bài tập

| Bài | File | Nội dung | Hàm / lớp công khai |
|---|---|---|---|
| 6.1 | `ch6_confidence_interval.py` | Trung bình, phương sai hiệu chỉnh, CI Student-t, độ phủ Monte Carlo | `sample_mean_and_unbiased_var`, `confidence_interval_mean`, `simulate_ci_coverage` |
| 6.2 | `ch6_mle_map.py` | Gaussian generative classifier (MLE) và Ridge (MAP) | `GaussianGenerativeClassifier`, `MAPRidgeRegression` |
| 6.3 | `ch6_poisson_mle.py` | MLE Poisson, Fisher, CI Wald | `poisson_mle`, `poisson_fisher_information`, `poisson_wald_ci` |
| 6.4 | `ch6_bernoulli_map.py` | MAP Bernoulli + tiên nghiệm Beta, credible interval | `bernoulli_map`, `bernoulli_credible_interval` |

Tài liệu trong `docs/`: `spec_ch6.md`, `analysis_ch6.md`, `giai_thich_code_ch6.md`,
`TEST_RESULT_ch6.md`, `CHECKLIST_CH6.md`, `FLOW_EXECUTION_ch6.md`,
`PROMPT_LOG_ch6.md`, `prompts_ch6.md`, và 3 prompt log dùng chung
(`PROMPT_LOG.md`, `PROMPT_LOG_cluade.md`, `prompt_log_gemini.md`).

## 2. Lệnh chạy (Windows PowerShell, từ gốc repo)

```powershell
python -m pytest chapters/ch6_estimation/tests/test_ch6.py -q
python chapters/ch6_estimation/scripts/run_examples_ch6.py
python chapters/ch6_estimation/scripts/experiment_ch6.py
```

Chạy riêng từng demo:

```powershell
python chapters/ch6_estimation/src/ch6_confidence_interval.py
python chapters/ch6_estimation/src/ch6_mle_map.py
python chapters/ch6_estimation/src/ch6_poisson_mle.py
python chapters/ch6_estimation/src/ch6_bernoulli_map.py
```

Linux/macOS: thay `python` bằng `python3`, dấu `\` bằng `/`.

## 3. Bằng chứng hiện có

| Tệp | Nội dung |
|---|---|
| `results/pytest_output.txt` | Log `32 passed` |
| `results/examples_output.txt` | Output 4 demo |
| `results/poisson_coverage.csv` | Độ phủ CI Wald theo `n` (M = 1000) |
| `results/regression_ridge_singular.txt` | Bằng chứng Ridge `α = 0` suy biến ném lỗi |

## 4. Giới hạn số học

- **CI Student-t** dựa trên giả định mẫu chuẩn; với dữ liệu lệch mạnh, độ phủ thực tế
  khác mức danh nghĩa.
- **Gaussian classifier** dùng hiệp phương sai chung (LDA) và `np.linalg.pinv`; nếu dữ
  liệu suy biến, kết quả phụ thuộc pseudo-inverse. Xác suất ổn định nhờ Log-Sum-Exp.
- **Ridge** không có intercept; `alpha = 0` + `XᵀX` suy biến → `ValueError`.
- **Poisson Wald CI** là xấp xỉ chuẩn, kém chính xác khi `λ` nhỏ; `λ̂ = 0` không có CI.
- **Bernoulli MAP** tại biên: nếu `α' ≤ 1` và `β' ≤ 1` mode không xác định, hàm trả `0.5`;
  nếu chỉ một phía `≤ 1`, mode là `0` hoặc `1`.
- `scipy.stats.beta.ppf` / `norm.ppf` / `t.ppf` là hàm thư viện được phép; chúng chỉ
  tính phân vị, không ước lượng tham số.

## 5. Điều kiện nghiệm thu

Theo `flow/checklist.md`. Trạng thái từng mục xem `docs/CHECKLIST_CH6.md` – đã tick đủ 11 mục.
