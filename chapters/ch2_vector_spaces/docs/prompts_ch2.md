# Prompt mẫu – Chương 2

Prompt mẫu theo từng bước flow. Không phải log thật; log thật ở `PROMPT_LOG_ch2.md`.

## Bước 3 – Sinh mã (theo spec)

```text
Đọc chapters/ch2_vector_spaces/docs/spec_ch2.md mục Bài 2.4. Cài đặt cholesky(A, tol=1e-12) và
solve_cholesky(A, b, tol=1e-12) trong chapters/ch2_vector_spaces/src/ch2_cholesky.py.
Ràng buộc: không dùng np.linalg.*; chỉ NumPy phần tử + vòng lặp; type hints;
docstring nêu công thức và O(n^3); kiểm tra vuông/đối xứng/NaN; ném ValueError
khi pivot <= tol; không mutate A.
```

## Bước 3 – Sinh test (oracle trước)

```text
Viết test cho cholesky trong chapters/ch2_vector_spaces/tests/test_ch2.py:
- 2 oracle: tính tay A=[[4,2],[2,3]] → L=[[2,0],[1,sqrt(2)]]; so np.linalg.cholesky
  với seed cố định.
- 2 biên: A không đối xứng; A không xác định dương [[1,2],[2,1]]; 1x1; NaN.
- 1 random seed: so np.linalg.solve và residual ‖Ax-b‖.
Không đặt np.linalg.* trong mã nguồn.
```

## Bước 5 – Đọc hiểu

```text
Giải thích cho tôi vì sao modified Gram–Schmidt cần trực giao hóa lại một lần,
và mất trực giao ảnh hưởng thế nào tới nghiệm bình phương tối thiểu.
Cho ví dụ số 2x2 để tôi tự kiểm tra.
```

## Bước 7 – Debug

```text
Test test_inverse_rejects_singular fail: inverse_matrix([[1,2],[2,4]]) không ném lỗi.
Tìm nguyên nhân gốc trong rref_and_pivots/inverse_matrix, giải thích vì sao điều kiện
len(pivots) < n sai trên ma trận [P|I], sửa một chỗ và thêm test hồi quy.
```

## Bước 8 – Dọn mã

```text
Rà chapters/ch2_vector_spaces/src/ch2_*.py: thiếu type hint, docstring thiếu độ phức tạp,
so sánh == 0 với số thực, hoặc mutate đầu vào. Liệt kê và sửa tối thiểu.
```
