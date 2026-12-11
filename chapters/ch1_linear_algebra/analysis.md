# Phân tích và giải thích Chương 1

## Bước 5 – Đọc, hiểu, tự giải thích mã

### 1. Nhóm phép toán cơ bản
- Chuyển vị: đổi vị trí chỉ số hàng/cột, phần tử A[i,j] sang B[j,i].
- Cộng: chỉ thực hiện khi hai ma trận cùng shape; cộng từng cặp phần tử.
- Nhân: mỗi phần tử kết quả là tích vô hướng giữa hàng i của A và cột j của B. Ba vòng lặp lần lượt chọn hàng, cột và chỉ số cộng dồn.
- Lũy thừa: chỉ áp dụng ma trận vuông. Thuật toán bình phương nhanh giảm số lần nhân từ k lần xuống O(log k) lần nhân ma trận.

### 2. Nhận dạng dạng ma trận
- Tam giác trên: các phần tử dưới đường chéo chính bằng 0 trong dung sai.
- Tam giác dưới: các phần tử trên đường chéo chính bằng 0 trong dung sai.
- Ma trận chéo đồng thời là tam giác trên và tam giác dưới.
- Đối xứng: A=Aᵀ. Hermitian: A=Aᴴ, tức A[i,j]=conj(A[j,i]).
- Dạng bậc thang: các pivot khác 0 dịch dần sang phải; dưới mỗi pivot bằng 0; hàng toàn 0 nằm cuối.

### 3. Định thức bằng Laplace
Với ma trận vuông A, khai triển theo hàng đầu:
`det(A)=Σ_j (-1)^j a[0,j] det(M[0,j])`.
Trường hợp cơ sở là ma trận 1×1 và 2×2. Mỗi nhánh đệ quy loại hàng đầu và cột j. Cách này dễ đối chiếu lý thuyết nhưng tăng chi phí rất nhanh, xấp xỉ O(n!).

### 4. Định thức bằng khử Gauss
Chọn phần tử có trị tuyệt đối lớn nhất trong cột hiện tại làm pivot (partial pivoting). Nếu phải đổi hai hàng, định thức đổi dấu. Sau khi đưa ma trận về tam giác trên, định thức bằng tích các pivot đã ghi nhận. Độ phức tạp O(n³).

### 5. Hạng và nghịch đảo
- Hạng là số pivot khác 0 sau khử Gauss.
- Gauss–Jordan ghép [A|I], chuẩn hóa pivot thành 1 rồi khử các phần tử còn lại trong cột. Nếu không tìm được pivot lớn hơn tol, ma trận suy biến và không có nghịch đảo.
- Công thức phụ hợp: A⁻¹=adj(A)/det(A), trong đó adj(A) là chuyển vị của ma trận phần bù đại số. Phương pháp này dùng Laplace nên phù hợp minh họa, không tối ưu cho ma trận lớn.

### 6. Ứng dụng hồi quy tuyến tính
Tạo X có cột đầu toàn 1 và cột thứ hai là x. Phương trình chuẩn `(XᵀX)w=Xᵀy` được giải bằng hàm Gauss–Jordan tự cài. Với x=[0,1,2], y=[1,3,5], ta nhận w=[1,2], dự đoán đúng dữ liệu và MSE=0.

## Bước 7 – Quy trình gỡ lỗi
Nếu kết quả lệch Oracle: ghi input nhỏ nhất gây lỗi, actual, expected; xác định sai công thức / shape / pivot / dung sai; sửa đúng một hàm; thêm regression test tái hiện lỗi. Không sửa mò hoặc bỏ test.

## Giới hạn số học
`tol` là ngưỡng quyết định pivot gần 0, không phải bảo đảm mọi ma trận gần suy biến đều được phân loại chính xác tuyệt đối. Với bài toán lớn hoặc điều kiện kém, sai số dấu phẩy động có thể ảnh hưởng rank và inverse. Laplace chỉ dùng cho ma trận nhỏ. Kiểm thử dùng `atol=1e-8`, `rtol=1e-6`.
