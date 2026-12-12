# Phân tích Chương 6 – Đặc trưng mẫu & Ước lượng

Đặc tả chi tiết ở `spec_ch6.md`; giải thích từng hàm ở `giai_thich_code_ch6.md`.

## 1. Bài 6.1 – Khoảng tin cậy

Công thức: `X̄ = (1/n)Σxᵢ`, `S'² = Σ(xᵢ−X̄)²/(n−1)`, `CI = X̄ ± t_{1−α/2, n−1}·S'/√n`.
Phương sai chia `n−1` để không chệch; `t.ppf` được RULES cho phép, `t.interval` bị cấm.

Thực nghiệm độ phủ (`simulate_ci_coverage`, M = 1000, seed 42): độ phủ `0.9520`, nằm
trong khoảng lý thuyết `0.9365–0.9635` quanh 0.95. Cùng seed cho cùng kết quả
(`test_coverage_is_reproducible_and_near_nominal`).

Với `n = 100` (M = 500, seed 7), độ phủ nằm trong `[0.92, 0.98]`; `n` càng lớn, `t` tiến
gần `z` và độ phủ càng sát mức danh nghĩa.

## 2. Bài 6.2A – Gaussian generative classifier (LDA, MLE)

Ước lượng: `π̂ₖ = Nₖ/N`, `μ̂ₖ = (1/Nₖ)Σxᵢ`, `Σ̂ = (1/N)ΣₖΣ(xᵢ−μ̂ₖ)(xᵢ−μ̂ₖ)ᵀ`.
Điểm phân loại: `log π̂ₖ − ½(x−μ̂ₖ)ᵀΣ̂⁻¹(x−μ̂ₖ)`, chuẩn hoá bằng Log-Sum-Exp để tránh
tràn số khi tính `exp` của số lớn.

`Σ̂` chia `N` (MLE) chứ không phải `N−1`; `np.linalg.pinv` được dùng để chịu được hiệp
phương sai suy biến (RULES Chương 6 không cấm `pinv`). Nhãn được giữ nguyên kiểu
(`str`, `int`, `float`) làm khoá dict, không ép về `int`.

Demo 2 lớp 2 chiều: độ chính xác `1.0000`, mỗi hàng xác suất có tổng 1.
Ca biên: `fit` lại phải reset `classes_/priors_/means_/cov_` (test `refit_resets_state`),
`predict` trước `fit` → `RuntimeError`, sai số chiều → `ValueError`.

## 3. Bài 6.2B – Ridge như MAP

Prior `w ~ N(0, τ²I)`, nhiễu `ε ~ N(0, σ²)`, `α = σ²/τ²`. Nghiệm dạng đóng
`ŵ = (XᵀX + αI)⁻¹Xᵀy`, giải bằng Gauss–Jordan (`rref_and_pivots`) tái dùng từ Chương 2.

- `α` lớn → co mạnh về 0 (`test_ridge_large_alpha_shrinks_weights`).
- `α = 0` và `XᵀX` suy biến → `ValueError` thay vì trả nghiệm rác.
- Không có intercept: dữ liệu cần chuẩn hoá/centering trước nếu muốn hệ số tự do.

Demo 4 đặc trưng, nhiễu nhỏ: `ŵ = [1.460, −1.878, 0.473, 2.915]` so với `w` thật
`[1.5, −2, 0.5, 3]`, MSE huấn luyện `0.0577` – chênh lệch do regularization có chủ đích.

## 4. Bài 6.3 – MLE Poisson

`ℓ(λ) = Σ(xᵢlogλ − λ − log xᵢ!)`, `λ̂ = x̄`, `I(λ) = n/λ`, `SE = √(λ̂/n)`,
`CI Wald = [max(0, λ̂ − z·SE), λ̂ + z·SE]`.

Demo: `n = 15`, `x̄ = 2.2`, `I = 6.818`, `SE = 0.383`, CI 95% `[1.4494, 2.9506]`.
`λ̂ = 0` (toàn số đếm 0) → không xác định CI Wald → `ValueError` (đã ghi trong spec,
không trả `[0, 0]` giả tạo).

Thực nghiệm (`experiment_ch6.py`, λ = 4, M = 1000, seed 2026):

| n | Độ phủ | Trung bình λ̂ |
|---:|---:|---:|
| 10 | 0.949 | 3.9619 |
| 30 | 0.941 | 3.9745 |
| 100 | 0.953 | 3.9985 |

Độ phủ xấp xỉ 0.95; `n = 30` thấp hơn một chút là dao động Monte Carlo (sai số chuẩn
của ước lượng độ phủ với M = 1000 là `√(0.95·0.05/1000) ≈ 0.0069`).

## 5. Bài 6.4 – MAP Bernoulli + Beta prior

`α' = α + s`, `β' = β + n − s`, `s = Σyᵢ`; hậu nghiệm `Beta(α', β')`.
Trung bình hậu nghiệm `α'/(α'+β')`; MAP `(α'−1)/(α'+β'−2)` khi cả hai `> 1`.

Quy ước biên (chốt trong spec):
- `α' ≤ 1` và `β' ≤ 1` → mode không xác định → trả `0.5`.
- chỉ `α' ≤ 1` → mode `0`; chỉ `β' ≤ 1` → mode `1`.

Demo: `y` có 7/10 thành công, `α = 2, β = 3` → `α' = 9, β' = 6`, mean `0.6`,
MAP `0.615385`, credible interval 95% `[0.3514, 0.8234]`. Beta prior kéo mean về phía
`α/(α+β) = 0.4` so với MLE `0.7` – minh hoạ tác dụng của tiên nghiệm.

## 6. Câu hỏi phản biện (chuẩn bị bảo vệ)

1. Vì sao chia `n−1` cho phương sai mẫu? – Ước lượng không chệch; `np.var` mặc định
   `ddof=0` sẽ chệch.
2. Vì sao dùng `t` chứ không `z`? – Phương sai tổng thể chưa biết, thay bằng `S'`;
   `t` có đuôi dày hơn, đúng với `n` nhỏ.
3. Vì sao `pinv` chứ không `inv`? – Hiệp phương sai có thể suy biến (đặc trưng trùng);
   pseudo-inverse cho nghiệm bình phương tối thiểu thay vì ném lỗi.
4. Ridge khác OLS ở đâu? – Thêm `αI` vào `XᵀX`, tương đương prior Gaussian; đánh đổi
   chệch lấy phương sai.
5. Vì sao CI Wald của Poisson hỏng khi `λ̂ = 0`? – `SE = 0`, khoảng suy biến; cần CI
   chính xác (Garwood) hoặc kiểm định khác.

## 7. Việc chưa làm

- Chưa chạy linter/CI.
- Chưa có PNG (máy chưa cài `matplotlib`).
- Chưa so sánh CI Wald với CI chính xác của Poisson.
