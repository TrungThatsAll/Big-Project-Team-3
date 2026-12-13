# PROMPT_LOG – Phiên làm Chương 2 & Chương 6

> Ghi chú: đường dẫn `chapters/ch2_vs_6/` và `results_ch2/`, `results_ch6/` trong log là
> lịch sử phiên cũ; cấu trúc hiện tại là `chapters/ch2_vector_spaces/` và
> `chapters/ch6_estimation/` (mỗi chương có `src/`, `tests/`, `scripts/`, `results/`, `docs/`).

**Phiên:** 2026-12-13 · **Người dùng:** chủ repo · **AI:** Big Pickle (OpenCode)
**Phạm vi:** Chương 2 và Chương 6 trong `chapters/ch2_vs_6/`; không sửa
`chapters/ch1_*`, `chapters/ch3_*`, `flow/`, `mathml.py`.
**Nguồn:** prompt thực tế của phiên, giữ nguyên văn kể cả lỗi gõ. Phần có trước phiên này
được ghi rõ là tóm tắt, không phải nguyên văn.

Đây là bản log đầy đủ dùng chung cho cả hai chương. Bản lọc theo chương nằm ở
`PROMPT_LOG_ch2.md` và `PROMPT_LOG_ch6.md`.

## 1. Nhật ký prompt thực tế

| Mã | Prompt nguyên văn | Việc AI đã làm | Kết quả / bằng chứng |
|---|---|---|---|
| S2-01 | `đọc flow và rules lên kế hoạch sửa chương 2 và 6` | Đọc `flow/RULES.md`, `checklist.md`, `risks.md`, `prompt_templates.md`, `pivot/spec_pivot.md`; rà 4 file Ch2/Ch6 | Phát hiện `ch2_pca.py` gọi `np.linalg.eigh` (cấm), `ch6_mle_map.py` ép `int(c)`, không reset state, thiếu validate; cả hai chương thiếu spec/test |
| S2-02 | `ngoài 2 chương 2 và 6 ko cần đụng tới các tác nhân khác nên chỉnh 2 chương đấy thôi k cần chapter , 2 niếu rules cho phép thì dùng` | Chốt phạm vi, giữ `np.linalg.pinv` và `scipy.stats.t.ppf` vì RULES cho phép | Kế hoạch rút gọn: 4 file sửa + 4 file mới |
| S2-03 | `chỉnh 2 chương` | Sửa 4 module Ch2/Ch6; thêm `spec_ch2.md`, `spec_ch6.md`, `test_ch2.py`, `test_ch6.py` | 36 test pass; 4 demo chạy; độ phủ CI Monte Carlo 0.952 |
| S2-04 | `đọc chương 1 những phần md có những gì mình còn thiếu gì` | Đọc 9 file `.md` của Ch1, lập bảng đối chiếu | Danh mục tài liệu Ch1 và danh sách thiếu của Ch2/Ch6 |
| S2-05 | `lên kế hoạch bổ xung các phần còn thiếu và thêm 2 bài toán khác vào mỗi chương 2 và 6` | Đề xuất 2 phương án bài mới/chương + 2 mức tài liệu; hỏi chốt | Kế hoạch Phase 0–6 |
| S2-06 | (chọn đáp án) `Gram–Schmidt + Cholesky / Poisson MLE + Bernoulli MAP` và `Đầy đủ như Ch1 (8 file/chương)` | Chốt danh sách file, API, oracle, biên, thứ tự thực hiện | Kế hoạch cuối cùng |
| S2-07 | `hong ấy fen thu thập log trong phiên chat này làm mục 10 cho tôi ln đi` | Dựng log phiên theo format `PROMPT_LOG.md` của Ch1 (khi đó còn ở Plan mode) | Nội dung log này |
| S2-08 | `làm theo 2 plan gần nhất` | Thêm `ch2_gram_schmidt.py`, `ch2_cholesky.py`, `ch6_poisson_mle.py`, `ch6_bernoulli_map.py`, test, spec, `run_examples_*`, `benchmark_ch2.py`, `experiment_ch6.py` | Test tăng lên 63; CSV benchmark và độ phủ; 8 demo chạy |
| S2-09 | (tiếp tục phiên) người dùng chuyển thư mục sang `chapters/ch2_vs_6/` | Di chuyển 4 module mới theo, cập nhật import test, cập nhật spec, chạy lại toàn bộ | 63 test pass; sửa nhầm thư mục lồng khi chạy lệnh |
| S2-10 | `thu thập log thành file md` | Gộp log phiên thành `PROMPT_LOG.md` (file này) | Log đầy đủ, kèm bản lọc theo chương |

## 2. Lỗi AI / phát hiện trong phiên

1. **`inverse_matrix` không phát hiện ma trận suy biến.** Hàm kiểm tra `len(pivots) < n`
   trên ma trận bổ sung `[P | I]`; với `[[1,2],[2,4]]` RREF vẫn có 2 pivot (một pivot rơi
   vào khối `I`) nên không ném lỗi. Test `test_inverse_rejects_singular` bắt được. Sửa
   thành `pivots != list(range(n))`. Đây là bug có sẵn trong mã gốc, không do phiên này tạo.
2. **`ch6_confidence_interval` truy cập `x.ndim` trước khi chuẩn hóa** → `AttributeError`
   nếu đầu vào là list. Đã chuyển sang `_as_1d_finite(x)` trước khi kiểm `n`.
3. **Ridge dùng `len(pivots) < d`** – cùng lỗi logic với `inverse_matrix`. Đã sửa thành
   `pivots != list(range(d))`; test `test_ridge_alpha_zero_singular_raises` khoá lại.
4. **Nhãn lớp bị ép `int(c)`** trong bản gốc làm mất nhãn chuỗi/float. Đã giữ nguyên kiểu
   bằng `np.unique(y)` và dict khoá gốc; test `keeps_string_labels` khoá lại.
5. **State không reset khi `fit` lại** (priors/means/cov cộng dồn) → đã reset đầu `fit`;
   test `refit_resets_state`.
6. **Một lần `edit` không thay đổi gì** vì `oldString` và `newString` giống nhau
   (docstring lớp) – không ảnh hưởng mã, đã bỏ qua.
7. **Tạo nhầm thư mục lồng `chapters/ch2_vs_6/chapters/...`** khi chạy lệnh có đường dẫn
   tương đối trong lúc `workdir` đã là `chapters/ch2_vs_6`. Đã xóa và chạy lại bằng đường
   dẫn từ gốc repo.

## 3. Bằng chứng kiểm chứng của phiên

```text
python -m pytest chapters/ch2_vs_6/test_ch2.py chapters/ch2_vs_6/test_ch6.py -q
→ 63 passed in 1.80s   (Ch2: 31, Ch6: 32)

python chapters/ch2_vs_6/run_examples_ch2.py   → 4 demo chạy thành công
python chapters/ch2_vs_6/run_examples_ch6.py   → 4 demo chạy thành công
python chapters/ch2_vs_6/benchmark_ch2.py      → results_ch2/qr_cholesky_benchmark.csv
python chapters/ch2_vs_6/experiment_ch6.py     → results_ch6/poisson_coverage.csv
```

- Môi trường: Windows, Python 3.15.0rc3, NumPy 2.5.4, SciPy 1.18.1, pytest 9.2.0.
- Log pytest và demo: `results_ch2/`, `results_ch6/`.
- Chưa chạy CI; chưa chạy lại test Ch1/Ch3/Ch5.

## 4. Bối cảnh trước phiên (tóm tắt, không nguyên văn)

- Yêu cầu tạo `AGENTS.md` gọn ở gốc repo → chưa ghi.
- Hỏi số bài Chương 1 và khác biệt Ch1 vs Ch2/Ch6 → Ch1: 4 bài chính + 7 nhóm ví dụ +
  2 thí nghiệm; Ch2/Ch6 mỗi chương 2 bài, chưa có pytest.
- Ban đầu thống nhất giữ file ở gốc repo, không tạo package `chapters/`; sau đó người dùng
  tự chuyển thành `chapters/ch2_vs_6/`.

## 5. Việc sinh viên phải tự xác nhận

- Đối chiếu lại thứ tự/nội dung prompt với trí nhớ hoặc lịch sử trình duyệt; bổ sung nếu
  có phiên khác.
- Viết phản tư cá nhân (mục 9 checklist) – log này chỉ là bằng chứng quá trình.
- Không tick mục 11 (commit) cho đến khi commit thật.
