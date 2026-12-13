# Phân tích và phản biện

- LP nhà xuất bản: chuyển 800 từ C→A, 600 từ D→B, chi phí 64.000 nghìn đồng; hai kho dư 200 mỗi kho. Cột giả nhận phần cung dư và có chi phí 0. Cung thiếu không thể đáp ứng đầy đủ hàng thật; chế độ vận tải mở theo slide dùng điểm phát giả với chi phí 0 và ghi rõ lượng thiếu. Mô hình LP 2 biến có nghiệm (2,2), giá trị 10.
- Tính lồi: Jensen chỉ thử hữu hạn nên không chứng minh tổng quát; Hessian PSD tại mọi điểm trên miền lồi cho hàm C² là tiêu chuẩn lồi. PD là điều kiện đủ cho lồi chặt nhưng không cần (x⁴). Minors đầu chỉ kiểm tra PD; PSD dùng trị riêng Jacobi từ Ch2. Sai phân Ch3 phụ thuộc bước delta và thang đo.
- Cắt thanh: với lượng đúng nhu cầu, tổng chiều dài sản phẩm là hằng số, nên tối thiểu số thanh đồng nghĩa tối thiểu phần dư. DP trạng thái nhu cầu còn lại duyệt mẫu không rỗng. Độ phức tạp phụ thuộc tích (d_i+1), có giới hạn tránh quá tải. Slide PDF trang 10 ghi ràng buộc số lượng đúng nhu cầu; mẫu không tối đại cần được giữ nếu cần để thỏa đẳng thức.
- Đa giác: kiểm mọi đỉnh thuộc nửa mặt phẳng mỗi cạnh, loại đỉnh trùng và tự cắt. Chiếu lên cạnh/đỉnh là nghiệm gần nhất nếu điểm ngoài; điểm trong giữ nguyên. QP dùng P=I, q=-a, Gx<=h. CVXOPT chưa được xác minh thực thi.
- GD: bước quá lớn có thể phân kỳ; cờ hội tụ chỉ dựa trên chuẩn gradient, không đảm bảo cực tiểu toàn cục nếu hàm không lồi. Backtracking giảm bước khi Armijo không đạt; momentum có thể không đơn điệu. Newton giải hệ Hessian qua Cholesky Ch2, yêu cầu PD ở bước giải. Trên quadratic điều kiện tốt, Newton nhanh hơn nhưng mỗi vòng O(n³), sai phân Hessian O(n²) lần gọi hàm.
- Lagrange: giải KKT bằng Gauss Ch3, H PD và A độc lập hàng đảm bảo nghiệm cực tiểu duy nhất. Ví dụ x²+y², x+y=1 cho (1/2,1/2), lambda=-1.
- ML: X chứa một cột đặc trưng và bias, loss ||Xw-y||²/(2m); nghiệm oracle lstsq [2,1]. Đây là bài tự đặt minh họa, không phải dữ liệu thực. Dùng gradient số Ch3 thay vì thư viện autograd. Ch6 có thể tái sử dụng GD qua namespace ổn định.

## Câu hỏi phản biện
1. Hàm lồi: nếu điểm khác tốt hơn, đoạn nối đến điểm đó tạo điểm lân cận có giá trị thấp hơn, mâu thuẫn cực tiểu địa phương.
2. Newton nhanh vì dùng độ cong; chi phí xây Hessian và giải hệ lớn hơn GD; không bảo đảm đi đúng hướng khi Hessian không PD.
3. Vận tải cân bằng có tổng cung=cầu; vận tải mở cung dư thêm điểm thu giả. Thiếu cung thêm điểm phát giả chi phí 0 theo slide; lượng giả không phải hàng thật.
4. Hessian singular có thể vẫn lồi; không được dùng Sylvester PD để kết luận tất cả hàm lồi.

Giới hạn: tối ưu lồi không đồng nghĩa mọi thuật toán hội tụ với mọi bước; kiểm thử hữu hạn không thay thế chứng minh. Frank–Wolfe là nội dung nâng cao tùy chọn, chưa triển khai. Đã đối chiếu slide PDF trang 2–13; CVXOPT và Windows chưa xác minh.

Portable: dùng SLSQP cho bài chiếu QP (không dùng cho GD/Newton tự cài); tìm điểm khả thi bằng LP trước, kiểm trạng thái và ràng buộc. Đây là chế độ dự phòng, không thay CVXOPT theo đề.
