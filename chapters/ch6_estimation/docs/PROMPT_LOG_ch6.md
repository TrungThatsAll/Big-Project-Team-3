# Nhật ký prompt – Chương 6

> Ghi chú: đường dẫn `chapters/ch2_vs_6/` và `results_ch2/`, `results_ch6/` trong log là
> lịch sử phiên cũ; cấu trúc hiện tại là `chapters/ch6_estimation/` (có `src/`, `tests/`,
> `scripts/`, `results/`, `docs/`).

**Phiên:** 2026-12-13 · **Người dùng:** chủ repo · **AI:** Big Pickle (OpenCode)
**Phạm vi:** Chương 6 trong `chapters/ch2_vs_6/`; không sửa chương khác.

Bảng log đầy đủ của phiên nằm ở `PROMPT_LOG.md` (hai chương làm chung một phiên).
Bản lọc riêng Chương 2 ở `PROMPT_LOG_ch2.md`. Dưới đây là các mục liên quan trực tiếp
Chương 6.

## 1. Nhật ký prompt thực tế (phần Chương 6)

| Mã | Prompt nguyên văn | Việc AI đã làm | Kết quả / bằng chứng |
|---|---|---|---|
| S2-01 | `đọc flow và rules lên kế hoạch sửa chương 2 và 6` | Rà `ch6_mle_map.py`, `ch6_confidence_interval.py` theo RULES | Phát hiện `int(c)` làm mất nhãn, state không reset khi `fit` lại, thiếu validate; `pinv` và `t.ppf` được phép |
| S2-02 | `ngoài 2 chương 2 và 6 ko cần đụng tới các tác nhân khác ... 2 niếu rules cho phép thì dùng` | Giữ `np.linalg.pinv`, `scipy.stats.t.ppf`; chỉ tự cài phần bị cấm | Kế hoạch rút gọn |
| S2-03 | `chỉnh 2 chương` | Sửa validate, giữ nhãn gốc, reset state, sửa điều kiện suy biến; thêm `test_ch6.py` | 30 test Ch6 pass (thời điểm đó) |
| S2-05 | `lên kế hoạch bổ xung các phần còn thiếu và thêm 2 bài toán khác vào mỗi chương 2 và 6` | Đề xuất Poisson MLE + Bernoulli MAP | Được chọn ở S2-06 |
| S2-06 | (chọn) `Poisson MLE + Bernoulli MAP` và `Đầy đủ như Ch1 (8 file/chương)` | Chốt API/oracle/biên | Kế hoạch cuối cùng |
| S2-07 | `hong ấy fen thu thập log trong phiên chat này làm mục 10 cho tôi ln đi` | Dựng log phiên | `PROMPT_LOG_ch2.md` |
| S2-08 | `làm theo 2 plan gần nhất` | Thêm `ch6_poisson_mle.py`, `ch6_bernoulli_map.py`, test, spec, experiment | Test Ch6 tăng lên 32 |
| S2-09 | (tiếp tục phiên) chuyển thư mục sang `chapters/ch2_vs_6/` | Cập nhật import test, chạy lại toàn bộ | 63 test cả hai chương pass |

## 2. Lỗi AI / phát hiện (phần Chương 6)

1. **`ch6_confidence_interval` truy cập `x.ndim` trước khi chuẩn hoá** → `AttributeError`
   nếu đầu vào là list. Đã chuyển sang `_as_1d_finite(x)` trước khi kiểm `n`.
2. **Ridge dùng `len(pivots) < d`** để phát hiện suy biến – cùng lỗi logic với
   `inverse_matrix` (pivot có thể rơi vào khối `I` của ma trận bổ sung). Đã sửa thành
   `pivots != list(range(d))`; test `test_ridge_alpha_zero_singular_raises` khoá lại.
3. **Nhãn lớp bị ép `int(c)`** trong bản gốc làm mất nhãn chuỗi/float. Đã giữ nguyên kiểu
   bằng `np.unique(y)` và dict khoá gốc; test `keeps_string_labels` khoá lại.
4. **State không reset khi `fit` lại** (priors/means/cov cộng dồn) → đã reset đầu `fit`;
   test `refit_resets_state`.

## 3. Bằng chứng kiểm chứng của phiên

```text
python -m pytest chapters/ch2_vs_6/test_ch6.py -q
→ 32 passed in 1.64s

python chapters/ch2_vs_6/run_examples_ch6.py  → 4 demo chạy thành công
python chapters/ch2_vs_6/experiment_ch6.py    → results_ch6/poisson_coverage.csv
```

- Môi trường: Windows, Python 3.15.0rc3, NumPy 2.5.4, SciPy 1.18.1, pytest 9.2.0.
- Chưa chạy CI; chưa chạy lại test Ch1/Ch3/Ch5.

## 4. Việc sinh viên phải tự xác nhận

- Đối chiếu lại prompt với lịch sử thật; bổ sung nếu có phiên khác.
- Viết phản tư cá nhân (mục 9 checklist).
- Không tick mục 11 (commit) cho đến khi commit thật.
