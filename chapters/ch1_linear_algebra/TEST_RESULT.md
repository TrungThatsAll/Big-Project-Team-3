# Báo cáo kiểm thử Chapter 1

Môi trường lần chạy: Python 3.13.5, NumPy 2.3.5, pytest 9.0.2, Matplotlib 3.10.8, Linux x86_64. Python 3.10+ được yêu cầu; chưa chạy riêng trên Windows/Python 3.10.

Lệnh chạy tại thư mục chương: `python -m pytest -q`.

```text
........................................................................ [ 45%]
........................................................................ [ 90%]
................                                                         [100%]
160 passed in 0.34s
```

- Test gốc: 11; bộ Oracle bổ sung: 108 (100 theo 20 hàm công khai + 8 ca kích thước); bộ regression và kiểm chứng bổ sung: 41. Tổng 160.
- Trước sửa: 119 test cũ pass; regression chạy riêng 6 fail, 17 pass. Lỗi đã sửa: determinant_gauss (1e-14), rank_gauss (1e-14), inverse_gauss_jordan (1e-14), inverse_adjugate (1e-7 và 1e-14), solve_linear_system (1e-14).
- Sau sửa: 142 test pass trước khi thêm 18 ca bổ sung. Cuối cùng 160 pass.
- Oracle: NumPy, tính tay, công thức đóng, bất biến; seed 42 và 2026, kiểm tra input không thay đổi; atol=1e-8, rtol=1e-6, riêng det nhỏ dùng atol=0. Có kiểm tra AST không gọi hàm đại số tuyến tính bị cấm trong source.
- `python run_examples.py`: 7 nhóm ví dụ chạy thành công; kết quả thô `results/examples_output.txt`.
- `python benchmark_ch1.py`: chạy thành công, 7 kích thước n=2..8, 3 lần đo/thuật toán; CSV và PNG trong results. Điều kiện số học cực kém bị từ chối theo tol, có ghi CSV. Không tuyên bố đúng với mọi ma trận.

Các kết quả này được đo trên bản cục bộ, chưa xác nhận bằng CI GitHub. Sinh viên phải tự đọc hiểu và chạy lại trên máy nhóm.
