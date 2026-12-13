# Chapter 2 – Không gian vector & Ánh xạ tuyến tính

Thư mục: `chapters/ch2_vector_spaces/`. Chỉ phụ thuộc NumPy. Toàn bộ thuật toán giải sẵn bị cấm
trong `flow/RULES.md` đều được tự cài đặt, không gọi `np.linalg.*` trong mã nguồn.

## 1. Bài tập

| Bài | File | Nội dung | Hàm / lớp công khai |
|---|---|---|---|
| 2.1 | `ch2_polynomial_derivative.py` | Ánh xạ đạo hàm `P₃[x] → P₂[x]`, cơ sở ảnh/hạt nhân, đổi cơ sở | `rref_and_pivots`, `inverse_matrix`, `analyze_polynomial_derivative` |
| 2.2 | `ch2_pca.py` | PCA tự cài: chéo hóa Jacobi, chiếu, tái tạo | `symmetric_eigh`, `CustomPCA` |
| 2.3 | `ch2_gram_schmidt.py` | Gram–Schmidt cải tiến, phân rã QR, bình phương tối thiểu | `modified_gram_schmidt`, `least_squares_qr` |
| 2.4 | `ch2_cholesky.py` | Phân rã Cholesky, giải hệ xác định dương | `cholesky`, `solve_cholesky` |

Tài liệu trong `docs/`: `spec_ch2.md`, `analysis_ch2.md`, `giai_thich_code_ch2.md`,
`TEST_RESULT_ch2.md`, `CHECKLIST_CH2.md`, `FLOW_EXECUTION_ch2.md`,
`PROMPT_LOG_ch2.md`, `prompts_ch2.md`, và 3 prompt log dùng chung
(`PROMPT_LOG.md`, `PROMPT_LOG_cluade.md`, `prompt_log_gemini.md`).

## 2. Lệnh chạy (Windows PowerShell, từ thư mục gốc repo)

```powershell
python -m pytest chapters/ch2_vector_spaces/tests/test_ch2.py -q
python chapters/ch2_vector_spaces/scripts/run_examples_ch2.py
python chapters/ch2_vector_spaces/scripts/benchmark_ch2.py
```

Chạy riêng từng demo:

```powershell
python chapters/ch2_vector_spaces/src/ch2_polynomial_derivative.py
python chapters/ch2_vector_spaces/src/ch2_pca.py
python chapters/ch2_vector_spaces/src/ch2_gram_schmidt.py
python chapters/ch2_vector_spaces/src/ch2_cholesky.py
```

Linux/macOS: thay `python` bằng `python3`, dấu `\` bằng `/`.

## 3. Bằng chứng hiện có

| Tệp | Nội dung |
|---|---|
| `results/pytest_output.txt` | Log `31 passed` |
| `results/examples_output.txt` | Output 4 demo |
| `results/qr_cholesky_benchmark.csv` | Thời gian tự cài vs NumPy (n = 5…40) |
| `results/regression_inverse_matrix.txt` | Bằng chứng bug `inverse_matrix` đã sửa |

## 4. Giới hạn số học (phải nêu khi bảo vệ)

- **`tol` là quyết định số học, không phải chứng minh toán học.** “Đối xứng” = `allclose`
  với `atol=tol`; “xác định dương” = mọi pivot Cholesky `> tol`. Ma trận SPD thật nhưng
  pivot nhỏ hơn `tol` sẽ bị từ chối.
- **Jacobi** chỉ dùng cho ma trận thực, đối xứng; số vòng quét tối đa `max_sweeps=100`.
- **QR** yêu cầu `m ≥ n` và hạng đầy đủ theo cột; cột phụ thuộc/vector 0 bị từ chối theo `tol`.
  Trực giao hóa lại 1 lần giảm mất trực giao do làm tròn, không chứng minh `QᵀQ = I` tuyệt đối.
- **Cholesky** chỉ áp dụng cho ma trận đối xứng; không kiểm tra chéo trội.
- Không hỗ trợ số phức; mọi đầu vào phải hữu hạn (NaN/inf bị từ chối).

## 5. Điều kiện nghiệm thu

Theo `flow/checklist.md`: 11 mục DoD và 3 gate. Trạng thái từng mục xem
`docs/CHECKLIST_CH2.md` – đã tick đủ 11 mục.
