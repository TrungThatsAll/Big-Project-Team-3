# Prompt mẫu – Chương 6

Prompt mẫu theo từng bước flow. Không phải log thật; log thật ở `PROMPT_LOG_ch6.md`.

## Bước 3 – Sinh mã (theo spec)

```text
Đọc chapters/ch6_estimation/docs/spec_ch6.md mục Bài 6.3. Cài đặt trong
chapters/ch6_estimation/src/ch6_poisson_mle.py:
- poisson_mle(x): λ̂ = x̄
- poisson_fisher_information(lam, n): n/lam
- poisson_wald_ci(x, confidence=0.95)
Ràng buộc: không dùng np.var/cov; chỉ scipy.stats.norm.ppf cho phân vị chuẩn;
kiểm tra số đếm không âm/nguyên, n>=2; λ̂=0 → ValueError; không mutate x.
```

## Bước 3 – Sinh test (oracle trước)

```text
Viết test cho ch6_poisson_mle trong chapters/ch6_estimation/tests/test_ch6.py:
- 2 oracle: tính tay x=[0,1,2,3,4] → λ̂=2, I(2,5)=2.5; so np.mean với seed cố định.
- 2 biên: đếm âm/không nguyên, n<2, NaN, λ̂=0, confidence ngoài (0,1).
- 1 random seed: CI khớp công thức λ̂ ± 1.95996·√(λ̂/n).
Không đặt np.var/cov/polyfit/lstsq/t.interval/norm.fit ở bất kỳ đâu trong mã nguồn.
```

## Bước 5 – Đọc hiểu

```text
Giải thích vì sao khoảng tin cậy Student-t dùng n-1 bậc tự do, và vì sao
CI Wald của Poisson suy biến khi λ̂ = 0. Cho ví dụ số với n=4 để tôi tự kiểm tra.
```

## Bước 7 – Debug

```text
Test refit của GaussianGenerativeClassifier fail vì priors/means/cov cộng dồn sau
lần fit thứ hai. Chỉ ra chỗ cần reset state, sửa tối thiểu và thêm test hồi quy.
```

## Bước 8 – Dọn mã

```text
Rà chapters/ch6_estimation/src/ch6_*.py theo RULES.md: liệt kê mọi lời gọi hàm bị cấm
(np.var, np.cov, np.polyfit, np.linalg.lstsq, t.interval, norm.fit), thiếu validate
hoặc mutate đầu vào. Sửa tối thiểu và chạy lại test.
```
