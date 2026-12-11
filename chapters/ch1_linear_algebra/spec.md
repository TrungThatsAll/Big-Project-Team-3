# SPEC – Chương 1: Ma trận và Định thức

> Bước 1 của Flow: đặc tả bài toán trước khi sinh mã. Bước 2: chốt Oracle độc lập.

## 1. Mục tiêu và phạm vi
Tự cài đặt các phép toán ma trận cơ bản, nhận dạng dạng ma trận, định thức, hạng, nghịch đảo và giải hệ tuyến tính phục vụ ví dụ hồi quy tuyến tính.

## 2. Quy ước chung
- Python 3.10+, NumPy chỉ dùng làm kiểu mảng, cấp phát mảng và phép toán phần tử cơ bản.
- Mọi đầu vào ma trận phải có `ndim == 2`; các hàm không được sửa dữ liệu đầu vào.
- Dữ liệu số thực chuyển sang `float64`; phép chuyển vị liên hợp hỗ trợ số phức.
- Dung sai mặc định: `tol=1e-12` cho pivot/định thức/nghịch đảo; `tol=1e-10` cho phân loại và hạng.
- Sai số kiểm thử: `atol=1e-8`, `rtol=1e-6`.
- Không dùng trong `src/`: `@`, `np.dot`, `np.matmul`, `np.linalg.det`, `np.linalg.inv`, `np.linalg.matrix_rank`, `np.linalg.solve`, `scipy.linalg.*`.

## 3. Đặc tả hàm

| Hàm | Đầu vào / shape | Đầu ra / shape | Công thức / quy tắc |
|---|---|---|---|
| `transpose(A)` | A: (m,n) | (n,m) | B[j,i] = A[i,j] |
| `conjugate_transpose(A)` | A: (m,n), có thể phức | (n,m) | B[j,i] = conjugate(A[i,j]) |
| `add(A,B)` | cùng (m,n) | (m,n) | C[i,j]=A[i,j]+B[i,j] |
| `multiply(A,B)` | A(m,n), B(n,p) | (m,p) | C[i,j]=Σ(k=0..n-1) A[i,k]B[k,j] |
| `matrix_power(A,k)` | A(n,n), k nguyên ≥0 | (n,n) | A⁰=I; nhân lặp bình phương nhanh |
| `is_*` | ma trận 2D | bool | kiểm tra đúng định nghĩa với dung sai |
| `determinant_laplace(A)` | A(n,n) | float | khai triển Laplace đệ quy |
| `determinant_gauss(A)` | A(n,n) | float | tích pivot sau khử Gauss, đổi hàng đổi dấu |
| `rank_gauss(A)` | A(m,n) | int | số pivot khác 0 sau khử Gauss có chọn pivot |
| `inverse_gauss_jordan(A)` | A(n,n) | (n,n) | biến đổi [A|I] → [I|A⁻¹] |
| `cofactor_matrix(A)` | A(n,n) | (n,n) | C[i,j]=(-1)^(i+j) det(M[i,j]) |
| `inverse_adjugate(A)` | A(n,n) | (n,n) | A⁻¹=adj(A)/det(A), adj(A)=Cᵀ |
| `solve_linear_system(A,b)` | A(n,n), b(n,) hoặc (n,1) | cùng dạng b | khử Gauss–Jordan có pivot |
| `linear_regression_normal_equation(x,y)` | x(n,), y(n,) | w(2,), dự đoán(n,), MSE | X=[1,x], (XᵀX)w=Xᵀy; mọi phép nhân dùng hàm tự cài |

## 4. Oracle được chốt trước khi code

### Bài 1 – Phép toán ma trận
A=[[1,2],[3,4]], B=[[2,0],[1,2]].
- A+B=[[3,2],[4,6]]
- AB=[[4,4],[10,8]]
- Aᵀ=[[1,3],[2,4]]
- A²=[[7,10],[15,22]]
- Đối chiếu độc lập trong tests bằng kết quả tính tay và `numpy` cơ bản.

### Bài 2 – Định thức và nghịch đảo
A=[[2,1,0],[1,2,1],[0,1,2]]. Khai triển theo hàng đầu: det(A)=2(4−1)−1(2−0)=4.
A⁻¹=(1/4)[[3,-2,1],[-2,4,-2],[1,-2,3]]. Kiểm tra A·A⁻¹=I.

### Bài 3 – Hạng ma trận
A=[[1,2,1,3],[2,4,0,2],[3,6,1,5]]. Hàng 2 trừ 2×hàng 1 cho [0,0,-2,-4]; hàng 3 trừ 3×hàng 1 cho [0,0,-2,-4]. Có đúng 2 hàng độc lập ⇒ rank(A)=2.

### Bài 4 – Ứng dụng hồi quy tuyến tính
x=[0,1,2], y=[1,3,5], mô hình y=w0+w1x. Oracle tính tay: w=[1,2], ŷ=[1,3,5], MSE=0. Đối chiếu độc lập với `numpy.linalg.lstsq` chỉ trong tests.

## 5. Trường hợp biên bắt buộc
- Ma trận 1×1; ma trận không vuông khi gọi định thức/nghịch đảo.
- Ma trận cần đổi hàng vì pivot đầu bằng 0.
- Ma trận suy biến (det=0) phải ném `ValueError` khi nghịch đảo.
- Ma trận chữ nhật khi tính hạng.
- Kích thước không tương thích khi cộng/nhân.
- Số mũ 0; số mũ âm hoặc không nguyên không hợp lệ.
- Ma trận phức cho chuyển vị liên hợp.
- Kiểm tra đầu vào không bị mutate.

## 6. Điều kiện nghiệm thu
Chỉ qua Quality Gate 1 khi spec và Oracle đã được duyệt; Gate 2 khi người thực hiện giải thích được từng thuật toán; Gate 3 khi toàn bộ pytest pass và sai số nằm trong ngưỡng quy định.
