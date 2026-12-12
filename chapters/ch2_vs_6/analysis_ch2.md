# Phân tích Chương 2 – Không gian vector & Ánh xạ tuyến tính

Tài liệu này giải thích thuật toán, ghi lại lỗi đã sửa và giới hạn số học. Đặc tả chi
tiết nằm trong `spec_ch2.md`; giải thích từng hàm nằm trong `giai_thich_code_ch2.md`.

## 1. Bài 2.1 – Gauss–Jordan, nghịch đảo, ánh xạ đạo hàm

**RREF có partial pivoting.** Với từng cột, chọn hàng có `|phần tử|` lớn nhất trong phần
còn lại để giảm sai số; nếu pivot `< tol` thì bỏ qua cột (cột tự do). Khử cả trên và dưới
pivot để ra dạng rút gọn.

**Nghịch đảo** = RREF của ma trận bổ sung `[P | I]`. Nếu danh sách pivot khác `0..n-1`
thì `P` suy biến. Đây là chỗ có **lỗi thật** trong bản gốc: điều kiện cũ chỉ kiểm tra
`len(pivots) < n`, nhưng trên ma trận `[P | I]` luôn đủ `n` pivot (một pivot có thể rơi
vào khối `I`), nên ma trận suy biến như `[[1,2],[2,4]]` không bị phát hiện. Đã sửa thành
`pivots != list(range(n))`; test `test_inverse_rejects_singular` khoá lại hành vi này.

**Ánh xạ đạo hàm.** Trong cơ sở chính tắc, cột `j` của `A` là toạ độ `f(xʲ) = j·xʲ⁻¹`,
nên `A` là ma trận 3×4 với các số `1, 2, 3` trên đường chéo lệch. Ảnh = span các cột trụ;
hạt nhân = các vector tự do từ RREF. Định lý số chiều `dim Im + dim Ker = 4` được kiểm
tra ngay trong hàm và cả trong test. Ma trận đổi cơ sở `A' = P₂⁻¹ A P₁` dùng chính
`inverse_matrix`.

## 2. Bài 2.2 – PCA tự cài

Các bước: centering → hiệp phương sai mẫu `XᵀX/(N-1)` → chéo hóa → chiếu lên `k` vector
riêng lớn nhất → tái tạo. Chéo hóa dùng **phép quay Jacobi** tự cài:

- Mỗi vòng quét, triệt tiêu từng phần tử ngoài đường chéo `(p, q)` bằng góc quay
  `θ = ½·atan2(2a_pq, a_qq − a_pp)`.
- Dừng khi phần tử ngoài đường chéo lớn nhất `≤ tol`, hoặc hết `max_sweeps`.
- Trả trị riêng **giảm dần** để `transform` lấy `k` cột đầu.

**Ca biên:** dữ liệu hằng → mọi phương sai bằng 0 → `explained_variance_ratio_` trả toàn 0
(không chia cho 0). `k = 0` → ma trận chiếu rỗng nhưng vẫn hợp lệ; `k > d` bị từ chối.

**Sai số thực nghiệm** (demo 300×3, seed 42): tổng tỷ lệ phương sai giải thích với
`k = 2` là `0.999795`, MSE tái tạo `9.55e-04`, `WᵀW ≈ I` với sai số `~1e-17`.

## 3. Bài 2.3 – Gram–Schmidt & QR

Dùng **modified Gram–Schmidt** (trừ từng cột một, không trừ cả ma trận) và **trực giao
hóa lại một lần**: sau khi tính `v`, trừ thêm hình chiếu còn sót lên các `qᵢ` cũ. Cách này
giảm mất trực giao khi các cột gần phụ thuộc, nhưng không loại bỏ hoàn toàn.

Hệ số `rᵢⱼ` cộng dồn cả hai lượt để giữ đúng `A = QR`. Nếu `‖vⱼ‖ ≤ tol` → cột phụ thuộc
tuyến tính → `ValueError` (QR “gầy” chỉ định nghĩa khi hạng đầy đủ theo cột).

Bình phương tối thiểu: `min‖Ax − b‖₂` ⇔ `Rx = Qᵀb`, giải bằng thay thế lùi vì `R` tam
giác trên. Độ phức tạp `O(m·n²)`.

**Benchmark** (`results_ch2/qr_cholesky_benchmark.csv`, median 3 lần, seed 42):

| n | QR tự cài (ms) | `np.linalg.qr` (ms) | Cholesky tự cài (ms) | `np.linalg.cholesky` (ms) |
|---:|---:|---:|---:|---:|
| 5 | 0.133 | 0.050 | 0.111 | 0.011 |
| 10 | 0.506 | 0.036 | 0.247 | 0.009 |
| 20 | 1.845 | 0.047 | 0.753 | 0.012 |
| 40 | 7.427 | 0.083 | 2.910 | 0.018 |

Đọc bảng: NumPy dùng LAPACK đã biên dịch nên nhanh hơn hàng chục lần; ở `n` nhỏ, số đo
của NumPy gần như là overhead gọi hàm. Tỷ lệ tăng của bản tự cài phù hợp bậc `O(n³)`
(QR `n=40` chậm ~56× so với `n=5`, lý thuyết 64×). Đây là **so sánh tốc độ**, không phải
so sánh độ chính xác.

## 4. Bài 2.4 – Cholesky

Công thức cột: `lⱼⱼ = √(aⱼⱼ − Σ_{k<j} lⱼₖ²)`, `lᵢⱼ = (aᵢⱼ − Σ_{k<j} lᵢₖlⱼₖ)/lⱼⱼ`.
Nếu pivot `≤ tol` → không xác định dương → `ValueError`. Kiểm tra đối xứng bằng
`allclose(M, Mᵀ, atol=tol)` trước khi phân rã.

Giải hệ 2 bước: `Ly = b` (tiến) rồi `Lᵀx = y` (lùi), `O(n³)`. Demo `[[4,2],[2,3]]` cho
`L = [[2,0],[1,√2]]`, residual `8.9e-16`.

**Giới hạn:** kiểm tra SPD bằng pivot là điều kiện số học trên ma trận đã cho; ma trận
gần suy biến có thể “qua” hoặc “trượt” tuỳ `tol`. Không có bước kiểm tra chéo trội hay
điều kiện `κ(A)`.

## 5. Câu hỏi phản biện (chuẩn bị bảo vệ)

1. Vì sao Jacobi thay vì QR algorithm? – RULES cấm `np.linalg.eigh`; Jacobi đơn giản,
   ổn định với ma trận đối xứng nhỏ, dễ chứng minh hội tụ.
2. Vì sao phải trực giao hóa lại trong Gram–Schmidt? – Mất trực giao do làm tròn; nêu
   ví dụ cột gần phụ thuộc và so sánh `‖QᵀQ − I‖` trước/sau.
3. `tol` ảnh hưởng thế nào? – Quyết định “phụ thuộc tuyến tính”/“xác định dương”;
   `tol` quá lớn từ chối ma trận hợp lệ, quá nhỏ nhận ma trận gần suy biến.
4. Vì sao QR giải được bình phương tối thiểu? – `Q` trực chuẩn nên chuẩn bất biến; phần
   dư nằm ngoài span(Q), chỉ cần giải hệ tam giác.
5. Nghịch đảo bằng Gauss–Jordan có ổn định không? – Không bằng phân rã; phù hợp ma trận
   nhỏ trong bài học, không dùng cho ma trận lớn/ill-conditioned.

## 6. Việc chưa làm

- Chưa chạy linter/CI; PEP 8 rà soát thủ công.
- Chưa có PNG benchmark vì máy hiện tại chưa cài `matplotlib` (script tự bỏ qua PNG).
- Chưa đo `κ(A)` định lượng cho các ca gần suy biến.
