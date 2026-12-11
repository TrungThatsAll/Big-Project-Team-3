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

## 7. Kết quả sửa lỗi số học (Bước 7)

Bộ kiểm thử cũ + Oracle trước sửa: 119 test pass. Regression độc lập mới: 6 fail, 17 pass trước sửa. Với A=s[[2,1],[1,2]], khi s=1e-14, det phải bằng 3e-28 nhưng Gauss trả 0, rank trả 0 thay vì 2, nghịch đảo và giải hệ báo lỗi; phụ hợp cũng báo lỗi tại s=1e-7. Nguyên nhân là so pivot/det với một ngưỡng tuyệt đối không phụ thuộc thang đo. Đặc biệt det thay đổi theo lũy thừa bậc n của scale nên không thể dùng cùng một ngưỡng det cho mọi n. Bản sửa chuẩn hóa A theo phần tử lớn nhất; phụ hợp kiểm tra hạng theo pivot rồi tính công thức trên ma trận đã chuẩn hóa. Regression dùng atol=0 cho det nhỏ nhằm phát hiện đúng lỗi. Dung sai vẫn là quyết định số học, không phải phân loại chính xác cho mọi ma trận gần suy biến.

## 8. Bài tự đặt và kết quả thực nghiệm

Bài cơ bản: ma trận 4×4 ở spec có định thức bằng tích định thức hai khối đường chéo, 6(m−3). Do đó khả nghịch khi m khác 3. Tại m=3 rank=3, kiểm tra bằng khử Gauss và NumPy. Bài ML: x=[0,1,2,3], y=[1,3,4,6]. XᵀX=[[4,6],[6,14]], Xᵀy=[14,29]. Giải hệ thu w0=1.1, w1=1.6. Dự đoán [1.1,2.7,4.3,5.9], MSE=0.05. Đây là ví dụ minh họa trên dữ liệu huấn luyện, không phải đánh giá khả năng tổng quát hóa.

Benchmark dùng seed 42, 3 lần đo, median, n=2..8. Tại n=8, Laplace khoảng 494 ms, Gauss khoảng 0.200 ms trong lần chạy đính kèm, nhanh hơn khoảng 2476 lần. Với n rất nhỏ, overhead có thể làm Gauss chậm hơn. Các số liệu chỉ là đo thực nghiệm trên môi trường chạy này, không phải thời gian cố định trên mọi máy. Đồ thị thang log và dữ liệu gốc nằm trong `results/`. Laplace có cây đệ quy theo các minor; Gauss dùng vòng lặp đa thức O(n³).

Ma trận A=[[1,1],[1,1+ε]] có κ₂ tăng khi ε giảm. Trong dữ liệu `conditioning.csv`, tại ε=1e-7, κ₂≈4e7, sai số tương đối max-entry của Gauss–Jordan ≈8e-11; tại ε=1e-13, κ₂≈4e13, cả hai hàm từ chối theo ngưỡng pivot. Đồ thị chỉ biểu diễn các điểm tính được, sai số bằng 0 được đặt tại epsilon máy để vẽ log; điểm từ chối vẫn ghi trong CSV. Không suy ra rằng sai số luôn tăng đơn điệu; nó phụ thuộc cấu trúc ma trận, thuật toán và cách làm tròn. Phương trình chuẩn có thể khuếch đại điều kiện; ứng dụng thực nên dùng QR/SVD thay vì nghịch đảo tường minh khi dữ liệu gần phụ thuộc.

## 9. Câu hỏi phản biện – gợi ý để tự giải thích

1. Vì sao Laplace không phù hợp n lớn? Mỗi bước sinh n bài toán cấp n−1, chi phí tăng theo giai thừa; Gauss chỉ cần O(n³).
2. Pivot lớn nhất có ích gì? Tránh chia cho phần tử gần 0 trong cột, hạn chế hệ số khử quá lớn; không bảo đảm loại hết sai số khi ma trận điều kiện kém.
3. Nếu pivot đầu bằng 0? Tìm hàng có trị tuyệt đối lớn nhất phía dưới, đổi hàng; định thức phải đổi dấu, Gauss–Jordan đổi cả hai vế. Nếu không có pivot vượt tol thì xét suy biến số học (hoặc bỏ cột khi tính hạng).
4. Vì sao không dùng abs(det)<tol để kết luận suy biến? det(sA)=s^n det(A); A có thể điều kiện tốt dù det rất nhỏ. Phải xét pivot theo thang đo và phân biệt suy biến toán học với số học.
5. Vì sao oracle phải độc lập? Nếu dùng chính hàm đang kiểm thử để tạo đáp án, cả hai có thể cùng sai. Đối chiếu công thức tay, thư viện chuẩn và tính chất bất biến.

Phần này là gợi ý học, không phải lời tự giải thích của sinh viên. Thành viên tự trình bày lại và ghi nhận phản tư cá nhân trước khi đánh dấu Gate 2.
