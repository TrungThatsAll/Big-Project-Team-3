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

## 7. Đặc tả bổ sung cho phiên sửa lỗi

- Ma trận số thực hữu hạn, 2D, sao chép `float64`. Hai hàm liên hợp/Hermitian hỗ trợ `complex128` để không làm mất phần ảo. Các hàm thực từ chối đầu vào phức, NaN và vô cực. Ma trận 0×0 có định thức 1, hạng 0, nghịch đảo rỗng theo quy ước. Dung sai phải hữu hạn, không âm.
- Các thuật toán khử Gauss, Gauss–Jordan, giải hệ và nghịch đảo phụ hợp sử dụng thang đo `s=max(abs(A))` và pivot trên `B=A/s` (trừ ma trận 0). Định thức `det(A)=s^n det(B)`; hạng bất biến khi nhân một vô hướng khác 0; `A⁻¹=B⁻¹/s`; giải `B x=b/s`. Với phụ hợp, kiểm tra pivot/hạng trước khi chia cho `det(B)`, không dùng ngưỡng tuyệt đối cho định thức. Dung sai pivot là tương đối; `rank_gauss` mặc định 1e-10, các hàm khử khác 1e-12. Nhận dạng dạng ma trận vẫn dùng dung sai tuyệt đối 1e-10.
- Oracle hồi quy lỗi: `A=s[[2,1],[1,2]]`, `s` thuộc {1e-7, 1e-14, 1e8}; det = 3s²; rank=2; inverse = [[2,-1],[-1,2]]/(3s); nghiệm của b=s[4,5] là [1,2]. Dùng sai số tương đối và atol=0 cho định thức rất nhỏ để tránh test pass khi kết quả sai bằng 0. Kiểm tra suy biến thực, đổi hàng, đầu vào bất biến.
- Mô hình số học: nếu pivot chuẩn hóa không vượt tol, hàm coi ma trận suy biến về số học; không đồng nghĩa chứng minh định thức toán học đúng bằng 0. Với ma trận điều kiện cực lớn, cần giảm tol có cân nhắc hoặc phương pháp độ chính xác cao. Định thức có thể underflow/overflow ngoài miền biểu diễn float64. Phương trình chuẩn bình phương số điều kiện của X, không khuyến nghị cho dữ liệu điều kiện kém.

## 8. Đề mẫu và đề tự đặt (dữ liệu + Oracle)

| Bài | Đầu vào | Oracle độc lập |
|---|---|---|
| Mẫu 3×3 | [[1,2,-1],[1,2,1],[2,3,0]] | det=2; inverse=[[-1.5,-1.5,2],[1,1,-1],[-0.5,0.5,0]] |
| Mẫu hạng 3×5 | [[1,2,1,3,4],[2,4,0,2,2],[3,6,1,5,6]] | hàng 3=hàng 1+hàng 2, hai hàng đầu độc lập; rank=2 |
| Mẫu tham số | [[m,1,0],[2,1,1],[0,0,2]] | det=2(m-2); khả nghịch m khác 2 |
| Mẫu phương trình | A=[[1,2],[3,4]], B=[[2,0],[1,2]]; (X−A)Aᵀ=B | X=[[-3,5],[3,4.5]]; nhân trực tiếp kiểm tra |
| Mẫu lũy thừa | diag(2,-3), k=4 | diag(16,81) |
| Tự đặt cơ bản | [[m,1,0,0],[3,1,1,0],[0,0,2,1],[0,0,0,3]] | det=6(m−3), rank=3 tại m=3, còn lại rank=4 |
| Tự đặt ML | x=[0,1,2,3], y=[1,3,4,6] | w=[1.1,1.6], dự đoán=[1.1,2.7,4.3,5.9], MSE=0.05; đối chiếu lstsq trong test |

Benchmark: seed 42, n=2..8, cùng ma trận cho hai phương pháp, đo median 3 lần; kiểm tra hai định thức nhất quán. Thí nghiệm điều kiện: A=[[1,1],[1,1+ε]], ε từ 1e-1 đến 1e-13, oracle nghịch đảo công thức 2×2 và κ₂ từ trị riêng giải tích; ghi sai số tương đối max-entry và residual max-entry. Mã mẫu và kết quả không phải bằng chứng Gate 2 của sinh viên.
