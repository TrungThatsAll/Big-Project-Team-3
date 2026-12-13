# Giải thích mã nguồn ngắn

- `chapters/ch5_optimization/mathml.py`: API 4 bài cũ; LP chuẩn hóa vận tải; kiểm nửa không gian; Hessian eigen/minors; DP cắt vật liệu; halfspaces và chiếu cạnh.
- `src/convexity.py`: tạo hai điểm ngẫu nhiên và hệ số t; so Jensen; gọi Ch3 Hessian số rồi Ch2 trị riêng Jacobi.
- `src/optimizers.py`: `Result` lưu nghiệm, đường đi, loss, norm gradient, số vòng lặp và cờ hội tụ. GD cập nhật v và x; Newton giải H p=-g bằng Cholesky rồi Armijo; Lagrange ghép ma trận KKT.
- `src/models.py`: thêm điểm thu giả vào vận tải, lập dạng chuẩn; LP 2 biến; closure tính MSE/2; QP CVXOPT kiểm solver status.
- `scripts/run_demo.py`: gọi các bài, in nghiệm và lưu 4 PNG; `tests` kiểm bằng đáp án độc lập.
- `mathml.py` gốc: re-export API Ch5 và pilot, giúp Ch3 dùng cùng phiên bản; không sao chép thuật toán.

Sinh viên nên chạy demo rồi giải thích vì sao cắt đúng lượng tối thiểu hóa phần dư, vì sao PSD khác PD, và vì sao phải xét cờ hội tụ trước khi dùng nghiệm.

`setup_portable.py`: tạo venv riêng, tự cài core và wheel CVXOPT, xác minh backend thật. `closest_polyhedron`: trả nghiệm và tên solver, dùng SciPy khi CVXOPT không import được.
