# Giải thích mã nguồn – Chương 1: Ma trận và Định thức

Tài liệu hỗ trợ tự học và vấn đáp, dựa trên `src/ch1.py` của bản V2. Đây là giải thích do AI hỗ trợ, không phải chứng nhận sinh viên đã tự hiểu mã (Gate 2). Mỗi hàm dưới đây có ví dụ nhỏ để tự tính trước khi chạy. Các Oracle thư viện chỉ dùng trong kiểm thử; không dùng thay cho thuật toán tự cài.

## 1. Kiến trúc và quy ước

- `src/ch1.py`: 20 hàm công khai và một hàm hỗ trợ `_matrix`.
- `tests/test_ch1.py`: kiểm thử ban đầu; `test_ch1_oracles.py`: kiểm thử độc lập theo từng API; `test_numerical.py`: regression, ổn định số học và bài tập.
- `run_examples.py`: bảy nhóm ví dụ; `benchmark_ch1.py`: đo thời gian và điều kiện số học. `results/` lưu đầu ra thực nghiệm.
- Chỉ số Python bắt đầu từ 0. Ma trận A có m hàng, n cột; A[i,j] là phần tử ở hàng i, cột j. Các số thực được chuyển sang float64. Chuyển vị liên hợp và Hermitian hỗ trợ complex128; các phép toán còn lại chỉ hỗ trợ số thực.
- `tol` kiểm tra dạng là ngưỡng tuyệt đối; `tol` cho pivot là ngưỡng tương đối sau khi chia ma trận cho phần tử có trị tuyệt đối lớn nhất. Ngưỡng pivot mặc định 1e-12, riêng rank là 1e-10. Đây là quyết định số học, không phải phép chứng minh suy biến chính xác.

### Hàm hỗ trợ `_matrix(A, complex_ok=False)`
- `np.asarray(A)` nhận dạng dữ liệu; `ndim != 2` loại vector/scalar. `np.iscomplexobj` từ chối số phức nếu hàm không hỗ trợ. `np.array(..., copy=True)` tạo bản sao để phép đổi hàng, chia pivot không sửa dữ liệu gốc. `np.isfinite` kiểm tra NaN/Inf.
- Đầu ra: ndarray (m,n), float64 hoặc complex128. Chi phí O(mn) thời gian và bộ nhớ. Ví dụ `[[1,2]]` hợp lệ, `[1,2]` bị từ chối; ma trận chứa NaN bị từ chối.
- Tự giải thích: tại sao `copy=True` quan trọng? Vì thao tác in-place trên bản sao không làm biến đổi mảng mà người gọi sở hữu.

## 2. Phép toán ma trận

### 2.1 `transpose(A)` – Chuyển vị
- **Công thức, I/O:** B[j,i]=A[i,j]; (m,n) → (n,m).
- **Code:** `_matrix` kiểm tra; `m,n=a.shape`; `out=np.zeros((n,m))` cấp phát đúng chiều; vòng i duyệt hàng và j duyệt cột, gán `out[j,i]=a[i,j]`.
- **Tính tay:** [[1,2,3],[4,5,6]] → [[1,4],[2,5],[3,6]]. Chuyển vị hai lần trở lại A.
- **Oracle:** `A.T`; test 1×1, input 1D sai, ma trận ngẫu nhiên. O(mn), bộ nhớ O(mn).
- **Vấn đáp:** Nếu A không vuông thì sao? Vẫn chuyển vị được; đổi kích thước, không cần det.

### 2.2 `conjugate_transpose(A)` – Chuyển vị liên hợp
- **Công thức, I/O:** B[j,i]=conj(A[i,j]); (m,n) thực/phức → (n,m) phức.
- **Code:** `_matrix(..., complex_ok=True)` giữ phần ảo; `np.result_type` chọn kiểu đủ chứa số phức; vòng lặp như transpose nhưng gán `np.conjugate(a[i,j])`.
- **Tính tay:** [[1+2j,3]] → [[1-2j],[3]]. Không chỉ đổi vị trí mà còn đổi dấu phần ảo.
- **Oracle:** `A.conj().T`; 1×1 phức, dữ liệu thực, input 1D không hợp lệ. O(mn).
- **Vấn đáp:** Vì sao không ép mọi ma trận sang float64? Làm vậy mất phần ảo, khiến phép liên hợp/Hermitian sai.

### 2.3 `add(A,B)` – Cộng
- **Công thức:** C[i,j]=A[i,j]+B[i,j]; hai input cùng (m,n), output (m,n).
- **Code:** tạo hai bản sao; so `a.shape != b.shape` để chặn broadcasting; cấp phát out, duyệt từng phần tử và cộng.
- **Tính tay:** [[1,2],[3,4]] + [[2,0],[1,2]] = [[3,2],[4,6]].
- **Oracle:** `A+B` trên hai mảng cùng shape. Kiểm tra ma trận chữ nhật, 1×1, shape lệch phải ValueError. O(mn).
- **Vấn đáp:** Tại sao không cho NumPy broadcasting? Cộng ma trận theo định nghĩa yêu cầu cùng số hàng và cột; broadcasting có thể tạo kết quả không đúng bài toán.

### 2.4 `multiply(A,B)` – Nhân
- **Công thức:** C[i,j]=Σ(k=0..n−1) A[i,k]B[k,j]. A(m,n), B(n,p), C(m,p).
- **Code:** `n2,p=b.shape`; kiểm tra n=n2. Hai vòng ngoài chọn ô (i,j); `total=0.0` khởi tạo tổng riêng cho từng ô; vòng k cộng tích hàng i của A với cột j của B; gán kết quả khi hết k.
- **Tính tay:** A=[[1,2],[3,4]], B=[[2,0],[1,2]] → C=[[4,4],[10,8]], C[0,0]=1×2+2×1=4.
- **Oracle:** `A@B` trong tests; thử (3,2)×(2,3), ma trận zero, lệch chiều, random. O(mnp), output O(mp) ngoài bản sao input.
- **Vấn đáp:** Tại sao không dùng `@`? Đề yêu cầu tự cài theo tổng tích. AB thường không bằng BA, thậm chí BA có thể không xác định.

### 2.5 `matrix_power(A,k)` – Lũy thừa
- **Công thức:** A⁰=I; Aᵏ với k nguyên không âm. Input vuông (n,n), output (n,n).
- **Code:** loại ma trận không vuông và k âm/không nguyên/bool; `result=I`, `base=A`, `exp=k`; nếu exp lẻ nhân result với base; chia nguyên exp cho 2; bình phương base khi còn số mũ. Bất biến: result·base^exp=A^k trước mỗi vòng.
- **Tính tay:** diag(2,−3)^4=diag(16,81). Khi k=0, vòng while không chạy, trả I.
- **Oracle:** `np.linalg.matrix_power` trong tests; k=0, âm, random. O(n³ log(k+1)+n²), bộ nhớ O(n²).
- **Vấn đáp:** Bình phương nhanh khác nhân k lần thế nào? Số lần nhân giảm còn O(log k) nhờ phân tích nhị phân; không tự hỗ trợ số mũ âm.

## 3. Nhận dạng ma trận

Tất cả trả về bool. Các hàm kiểm tra dạng có `tol=1e-10` và từ chối tol âm/không hữu hạn. Ma trận không vuông trả False cho tam giác, chéo, đối xứng, Hermitian. Dạng bậc thang cho phép ma trận chữ nhật.

### 3.1 `is_square(A)`
- **Định nghĩa/code:** m=n; `_matrix` kiểm tra dữ liệu và `return a.shape[0] == a.shape[1]`. Không yêu cầu det khác 0.
- **Ví dụ:** [[1,2],[3,4]] → True; [[1,2,3]] → False.
- **Oracle:** so hai chiều shape; 1×1, input 1D. So chiều O(1) nhưng tổng thời gian O(mn) do kiểm tra/sao chép.
- **Vấn đáp:** Ma trận vuông có chắc khả nghịch? Không; ví dụ ma trận zero vuông suy biến.

### 3.2 `is_upper_triangular(A,tol)`
- **Định nghĩa/code:** a[i,j]≈0 nếu i>j; i chạy từ 1, j chạy `range(i)`. Gặp trị tuyệt đối >tol thì False; nếu duyệt hết thì True.
- **Ví dụ:** [[1,2],[0,3]] → True; [[1,2],[4,3]] → False.
- **Oracle:** so với `np.triu(A)` bằng dung sai tuyệt đối; zero, không vuông. O(n²) đối với ma trận vuông (O(mn) gồm kiểm tra dữ liệu).
- **Vấn đáp:** Phần tử trên đường chéo có phải khác 0? Không. Chỉ yêu cầu bên dưới bằng 0.

### 3.3 `is_lower_triangular(A,tol)`
- **Định nghĩa/code:** a[i,j]≈0 nếu j>i; j chạy từ i+1 đến hết hàng; nếu vi phạm trả False.
- **Ví dụ:** [[1,0],[4,3]] → True; [[1,2],[0,3]] → False.
- **Oracle:** `np.tril(A)`; zero, không vuông. O(n²) với ma trận vuông, O(mn) gồm kiểm tra dữ liệu.
- **Vấn đáp:** Vì sao vòng j bắt đầu i+1? Để chỉ kiểm tra phía trên đường chéo, không buộc đường chéo bằng 0.

### 3.4 `is_diagonal(A,tol)`
- **Định nghĩa/code:** mọi phần tử ngoài đường chéo bằng 0; dùng `is_upper_triangular(...) and is_lower_triangular(...)`, tận dụng hai hàm có sẵn.
- **Ví dụ:** diag(2,0,−1) → True; [[1,0],[2,3]] → False.
- **Oracle:** so với `np.diag(np.diag(A))`; 1×1, chữ nhật. O(n²) với ma trận vuông, O(mn) gồm kiểm tra dữ liệu.
- **Vấn đáp:** Ma trận chéo có thể suy biến không? Có nếu một phần tử đường chéo bằng 0. Ma trận đơn vị là trường hợp đường chéo toàn 1.

### 3.5 `is_symmetric(A,tol)`
- **Định nghĩa/code:** A=Aᵀ; kiểm tra từng cặp `abs(a[i,j]-a[j,i]) > tol`; nếu có vi phạm trả False. Hàm dùng số thực.
- **Ví dụ:** [[2,1],[1,3]] → True; [[2,1],[0,3]] → False.
- **Oracle:** `np.allclose(A,A.T,atol=tol,rtol=0)`; 1×1, chữ nhật, random AᵀA. O(n²) với ma trận vuông, O(mn) gồm kiểm tra dữ liệu.
- **Vấn đáp:** Có thể chỉ duyệt nửa trên? Có, vì cặp (i,j) và (j,i) đối xứng nhau; code hiện tại kiểm tra cả hai cho dễ hiểu.

### 3.6 `is_hermitian(A,tol)`
- **Định nghĩa/code:** A=Aᴴ; `complex_ok=True`, so a[i,j] với `np.conjugate(a[j,i])`. Đường chéo phải là số thực trong dung sai.
- **Ví dụ:** [[2,1+2j],[1−2j,3]] → True; [[1j]] → False.
- **Oracle:** `np.allclose(A,A.conj().T,atol=tol,rtol=0)`; đường chéo ảo, chữ nhật, random. O(n²) với ma trận vuông, O(mn) gồm kiểm tra dữ liệu.
- **Vấn đáp:** Với số thực, Hermitian và đối xứng có khác không? Không, vì liên hợp số thực không đổi.

### 3.7 `is_row_echelon(A,tol)` – Bậc thang
- **Định nghĩa:** hàng zero ở cuối; vị trí phần tử khác 0 đầu tiên (pivot) của hàng dưới nằm bên phải pivot hàng trên; dưới pivot phải zero.
- **Code:** `prev=-1` lưu cột pivot trước; `zero_seen` đánh dấu đã gặp hàng zero. Tạo danh sách `nz` gồm cột có trị tuyệt đối >tol. Hàng có nz rỗng thì ghi nhận zero; nếu hàng khác zero xuất hiện sau hàng zero hoặc `nz[0]<=prev` thì False; cập nhật prev và kiểm tra phần tử dưới pivot.
- **Ví dụ:** [[1,2,3],[0,1,4],[0,0,0]] → True; [[0,0],[0,1]] → False.
- **Oracle:** xác định cột khác zero đầu tiên của từng hàng độc lập, kiểm tra chỉ số tăng và zero ở cuối. O(mn) (số pivot kiểm tra thêm không vượt min(m,n)); bộ nhớ tạm O(n) ngoài bản sao.
- **Vấn đáp:** Bậc thang khác bậc thang rút gọn? Bậc thang không bắt pivot bằng 1 và không bắt phía trên pivot bằng 0; RREF có hai yêu cầu đó.

## 4. Định thức và hạng

### 4.1 `determinant_laplace(A)`
- **Công thức:** det(A)=Σ_j(−1)^j a[0,j] det(M₀ⱼ), M₀ⱼ bỏ hàng đầu và cột j. Input vuông, output float.
- **Code:** n=0 trả 1 theo quy ước định thức rỗng; n=1 trả phần tử duy nhất; n=2 trả ad−bc. Với n lớn, `np.delete` tạo minor và gọi chính hàm đệ quy; `total` cộng có dấu luân phiên. Không dùng solver.
- **Tính tay:** [[2,1],[1,2]] → 4−1=3. Ma trận 3×3 [[1,2,−1],[1,2,1],[2,3,0]] có det=−3+4+1=2.
- **Oracle:** `np.linalg.det`; ma trận suy biến, 1×1, đổi hàng, random. O(n!) do T(n)=nT(n−1)+O(n³); chi phí lưu các minor trên một nhánh có thể O(n³).
- **Vấn đáp:** Vì sao không dùng Laplace cho n lớn? Số nhánh đệ quy tăng theo giai thừa, trong khi khử Gauss O(n³).

### 4.2 `determinant_gauss(A,tol=1e-12)`
- **Công thức:** det(A)=sⁿ det(A/s), s=max|aᵢⱼ|. Sau khử Gauss, det(A/s)=(-1)^q × tích pivot, q là số lần đổi hàng.
- **Code:** kiểm tra vuông và tol; n=0 trả 1, s=0 trả 0. Chia a cho s. Mỗi cột chọn `pivot_row=max(..., key=abs(...))`; pivot ≤tol thì trả 0 theo quy ước số học. Đổi hàng thì nhân `det` với −1, nhân tiếp với pivot. Với mỗi hàng r phía dưới, tính `factor=a[r,col]/pivot`, trừ factor lần hàng pivot trên các cột bên phải, đặt cột pivot về 0. Cuối cùng nhân lại sⁿ; tích pivot dùng `np.longdouble` trước khi chuyển float.
- **Tính tay:** [[0,1],[2,3]] đổi hàng thành [[2,3],[0,1]], det=−2×1=−2. Với s=1e−14 và A=s[[2,1],[1,2]], det=3e−28 chứ không phải 0.
- **Oracle:** `np.linalg.det`, công thức scale, det(AB)=det(A)det(B). Test hồi quy det nhỏ dùng atol=0. O(n³), bộ nhớ O(n²).
- **Vấn đáp:** Vì sao đổi hàng đổi dấu? Định thức là hàm luân phiên theo hàng. Pivot lớn giúp hạn chế chia cho số nhỏ. Nếu ma trận rất gần suy biến, tol có thể trả 0 dù det toán học khác 0.

### 4.3 `rank_gauss(A,tol=1e-10)`
- **Công thức:** rank bằng số pivot khác 0 của dạng bậc thang; input (m,n), output int.
- **Code:** `pivot_row` chỉ hàng pivot kế tiếp, `rank` đếm pivot. Ma trận rỗng/zero trả 0; chuẩn hóa scale. Duyệt cột, tìm hàng best từ pivot_row đến cuối. Nếu pivot nhỏ, `continue` bỏ qua cột (không tăng rank); nếu hợp lệ, đổi hàng, khử bên dưới, tăng rank và pivot_row. Dừng khi hết hàng.
- **Ví dụ:** [[1,2,1],[2,4,0],[3,6,1]] → khử hàng 2 và 3 cùng thành [0,0,−2], nên rank=2.
- **Oracle:** `np.linalg.matrix_rank` trên ca điều kiện hợp lý, rank(sA)=rank(A) cho s≠0. Test zero, suy biến, chữ nhật. O(mn min(m,n)), bộ nhớ O(mn).
- **Vấn đáp:** Vì sao không trả rank=0 khi gặp cột zero? Cột tiếp theo vẫn có pivot. Hạng số học gần ngưỡng có thể khác Oracle SVD do tiêu chí dung sai khác.

## 5. Nghịch đảo và giải hệ

### 5.1 `inverse_gauss_jordan(A,tol=1e-12)`
- **Công thức:** [B|I] → [I|B⁻¹] với B=A/s, suy ra A⁻¹=B⁻¹/s. Input (n,n), output (n,n).
- **Code:** kiểm tra vuông, tol; n=0 trả ma trận rỗng; s=0 báo lỗi. `np.concatenate` ghép B và I theo cột. Mỗi cột chọn hàng best, pivot ≤tol thì ValueError; đổi cả hàng của ma trận ghép; chia hàng pivot cho pivot để đưa về 1; duyệt mọi r khác col, trừ factor lần hàng pivot để đưa cả trên và dưới về 0. Lấy n cột bên phải rồi chia s.
- **Tính tay:** A=[[2,1],[1,1]], [A|I] → [[1,0,1,−1],[0,1,−1,2]], nên A⁻¹=[[1,−1],[−1,2]]. Kiểm tra nhân A với nghịch đảo được I.
- **Oracle:** `np.linalg.inv` và A·A⁻¹≈I; 1×1, cần đổi hàng, suy biến, scale. O(n³), O(n²) bộ nhớ.
- **Vấn đáp:** Tại sao phải đổi cả hai nửa? Mỗi phép biến đổi hàng là nhân trái bởi cùng ma trận sơ cấp; vế phải phải trải qua đúng chuỗi biến đổi đó.

### 5.2 `cofactor_matrix(A)`
- **Công thức:** C[i,j]=(−1)^(i+j) det(Mᵢⱼ). Input/output (n,n).
- **Code:** cấp phát cof; 1×1 trả [[1]] do det minor rỗng=1. Vòng i,j xóa hàng i và cột j, gọi Laplace, nhân dấu tương ứng và ghi cof.
- **Tính tay:** A=[[1,2],[3,4]] → C=[[4,−3],[−2,1]]. `C.T` mới là adj(A), không nhầm hai ma trận này.
- **Oracle:** dùng định thức thư viện trên các minor độc lập, công thức tay; 1×1 và input chữ nhật. Chi phí O(n²(n−1)!) cho n≥2, tương đương O(n·n!), bộ nhớ chịu chi phí đệ quy Laplace.
- **Vấn đáp:** Tại sao dấu xen kẽ? Phụ đại số có hệ số (−1)^(i+j), tạo bảng dấu +−+/−+−.

### 5.3 `inverse_adjugate(A,tol=1e-12)`
- **Công thức:** A⁻¹=adj(A)/det(A), áp dụng trên B=A/s rồi chia s.
- **Code:** kiểm tra shape, tol, s; gọi `rank_gauss(b,tol)` để từ chối hạng số học thấp hơn n; tính det bằng Laplace. Nếu det tính được bằng 0 thì ValueError. Gọi `cofactor_matrix(b)` và `transpose(...)`, chia cho det và scale. Không so trị tuyệt đối det trực tiếp với tol.
- **Tính tay:** A=[[1,2],[3,4]], det=−2, adj=[[4,−2],[−3,1]], nghịch đảo [[−2,1],[1.5,−0.5]]. Với A=1e−7 I₂, nghịch đảo=1e7 I₂; det=1e−14 nhưng vẫn khả nghịch.
- **Oracle:** `np.linalg.inv` và A·A⁻¹≈I, test 1×1, suy biến, scale. O(n²(n−1)!+n³), nên dùng minh họa ma trận nhỏ.
- **Vấn đáp:** Lỗi bản cũ ở đâu? Ngưỡng `abs(det)<tol` phụ thuộc đơn vị và kích thước: det(sA)=sⁿ det(A). Bản mới dùng pivot tương đối và tính trên ma trận chuẩn hóa; vẫn có thể gặp triệt tiêu số học với det rất gần 0.

### 5.4 `solve_linear_system(A,b,tol=1e-12)`
- **Công thức:** Ax=b; áp dụng Gauss–Jordan cho [A/s|b/s]. A(n,n), b(n,) hoặc (n,1), trả nghiệm cùng shape b.
- **Code:** kiểm tra b thực/hữu hạn, chuyển b vector sang cột và ghi `was_vector`. Kiểm tra shape. Chuẩn hóa cả A và b cùng scale để không đổi hệ. Chọn pivot, đổi hàng, chia pivot, khử mọi hàng còn lại tương tự inverse. Lấy phần vế phải; nếu input là vector thì trả cột dưới dạng 1D.
- **Tính tay:** 2x+y=5, x+y=3 ⇒ x=2,y=1. Nếu b=[5,3] thì output [2,1].
- **Oracle:** `np.linalg.solve`; nghiệm tính tay, cần đổi hàng, suy biến, input lệch shape, hệ co giãn. O(n³), bộ nhớ O(n²).
- **Vấn đáp:** Hàm có phân biệt hệ vô nghiệm và vô số nghiệm? Không; API này chỉ giải hệ vuông có nghiệm duy nhất, hai trường hợp còn lại cùng bị ValueError. Bài tự đặt dùng tham số ma trận 4×4, nên không yêu cầu phân loại đầy đủ hệ tổng quát.

## 6. Ứng dụng ML

### 6.1 `linear_regression_normal_equation(x,y)`
- **Bài toán:** tối thiểu hóa tổng (yᵢ−w₀−w₁xᵢ)². Từ điều kiện đạo hàm bằng 0, (XᵀX)w=Xᵀy, X gồm cột 1 và cột x. Input vector 1D cùng n≥2; output w(2,), y_hat(n,), mse float.
- **Code:** từ chối input phức/NaN/Inf và shape sai; cấp phát X(n,2), điền cột 0 bằng 1, cột 1 bằng x. Gọi `transpose`, `multiply` tự cài để có Xt, XtX, Xty. Gọi `solve_linear_system` để lấy w; vòng i tính dự đoán; `np.sum((yv-y_hat)**2)/n` tính MSE. Không dùng `lstsq` trong source.
- **Tính tay:** x=[0,1,2,3], y=[1,3,4,6]. XᵀX=[[4,6],[6,14]], Xᵀy=[14,29]. det=56−36=20. w₀=(14×14−6×29)/20=1.1; w₁=(4×29−6×14)/20=1.6. Dự đoán [1.1,2.7,4.3,5.9]. MSE=(0.01+0.09+0.09+0.01)/4=0.05.
- **Oracle:** `np.linalg.lstsq` trên X trong tests, công thức tay; x hằng bị từ chối vì X không đủ hạng, n=2, input sai, dữ liệu ngẫu nhiên. O(n) thời gian/bộ nhớ cho mô hình đúng hai tham số; với nhiều đặc trưng chi phí khác.
- **Vấn đáp:** Vì sao phương trình chuẩn kém ổn định khi X gần phụ thuộc? κ₂(XᵀX)=κ₂(X)² khi X đủ hạng cột. QR/SVD thích hợp hơn trong thực tế, nhưng ở bài này mục đích là tái sử dụng Gauss–Jordan. MSE ở đây là lỗi huấn luyện, không phải hiệu năng dự báo ngoài mẫu.

## 7. Đọc kiểm thử và tái hiện lỗi

- `test_independent_oracle` nhận tên hàm, đối số và kết quả độc lập. Nếu kết quả mong đợi là ValueError thì dùng `pytest.raises`; nếu bool thì so giá trị, nếu ndarray/float thì `assert_allclose`; hồi quy kiểm tra từng thành phần. So snapshot mảng trước/sau để phát hiện mutation.
- Hai ca chuẩn, hai ca biên, một ca random cho mỗi API công khai: 100 ca. Cùng 8 ca sai shape bổ sung, 11 ca gốc, 41 ca số học/bài tập cho tổng 160 ca trong bản kiểm thử hiện có. Seed cố định giúp tái lập; không phải mọi đầu vào đã được bao phủ.
- Lỗi thật trước sửa: A=s[[2,1],[1,2]], s=1e−14, Oracle det=3e−28 nhưng bản cũ trả 0. `atol=1e-8` có thể vô tình cho 0 pass, vì vậy dùng atol=0 và rtol=1e−6 trong regression định thức nhỏ. Bản mới chuẩn hóa scale trước chọn pivot. Xem log trong `results/` và `TEST_RESULT.md`.
- Đọc `benchmark_ch1.py` để phân biệt phép đo thời gian và phép đối chiếu Oracle. Benchmark là thí nghiệm, không phải kiểm chứng đúng cho mọi n. Đồ thị log phù hợp khi thời gian khác nhiều bậc độ lớn.

## 8. Kiểm tra đọc hiểu Gate 2 – lời giải tham khảo

Phần này trình bày lời giải và kết quả đối chiếu mã nguồn Chapter 1 do ChatGPT (GPT-6.2) hỗ trợ soạn ngày 12/12/2026. Các ví dụ đã được chạy lại trực tiếp trên bản Final V2. Đây là tài liệu để sinh viên đọc, kiểm tra và tự giải thích; không phải xác nhận sinh viên đã vượt qua Gate 2.

### 8.1. Tính tay tích ma trận và giải thích ba vòng lặp

Cho hai ma trận:

```text
A = [[1, 2, 3],       B = [[ 7,  8],
     [4, 5, 6]]            [ 9, 10],
                           [11, 12]]
```

A có kích thước 2×3, B có kích thước 3×2 nên tích AB có kích thước 2×2. Theo công thức C[i,j] = Σ A[i,k]B[k,j]:

- C[0,0] = 1×7 + 2×9 + 3×11 = 58.
- C[0,1] = 1×8 + 2×10 + 3×12 = 64.
- C[1,0] = 4×7 + 5×9 + 6×11 = 139.
- C[1,1] = 4×8 + 5×10 + 6×12 = 154.

Kết quả: `[[58, 64], [139, 154]]`.

Trong hàm `multiply(A, B)`, vòng lặp `i` chọn hàng của A, vòng lặp `j` chọn cột của B, vòng lặp `k` cộng từng tích giữa hàng i và cột j. Biến `total` được đặt lại bằng 0 trước khi tính mỗi phần tử. Nếu số cột A khác số hàng B, hàm báo `ValueError`. Độ phức tạp O(mnp) với A(m,n), B(n,p). Hàm tự cài không sử dụng `@`, `np.dot` hay `np.matmul`.

Đối chiếu: kết quả chạy `ch1.multiply(A, B)` khớp hoàn toàn với tính tay ở trên.

### 8.2. Ma trận cần đổi hàng, dấu định thức và nghịch đảo Gauss–Jordan

Chọn `A = [[0, 1], [2, 3]]`. Pivot đầu bằng 0, cần đổi hai hàng để chọn pivot khác 0.

Tính tay det(A) = 0×3 − 1×2 = −2. Sau đổi hàng, ma trận trở thành `[[2, 3], [0, 1]]`, định thức bằng 2. Do đổi hàng một lần làm đổi dấu, định thức ban đầu bằng −2.

Gauss–Jordan trên ma trận mở rộng (viết trên A gốc để minh họa):

```text
[0  1 | 1  0]    R1 ↔ R2    [2  3 | 0  1]
[2  3 | 0  1]      →        [0  1 | 1  0]

R1 ← R1/2:                  [1  1.5 | 0  0.5]
                             [0  1   | 1  0  ]

R1 ← R1 − 1.5 R2:           [1  0 | -1.5  0.5]
                             [0  1 |  1    0  ]
```

Vậy A⁻¹ = `[[-1.5, 0.5], [1, 0]]`. Kiểm tra AA⁻¹ = I₂.

Trong code thực tế, `inverse_gauss_jordan` chuẩn hóa A theo phần tử có trị tuyệt đối lớn nhất, chọn pivot lớn nhất theo trị tuyệt đối trong cột, đổi hàng nếu cần, chia hàng pivot và khử các hàng còn lại. Sau cùng chia phần nghịch đảo thu được cho hệ số scale để trả về nghịch đảo của A gốc. Chọn pivot giúp tránh chia cho 0 và giảm khuếch đại sai số làm tròn, nhưng không bảo đảm mọi ma trận đều có điều kiện tốt.

Kết quả chạy: det = −1.9999999999999998 (xấp xỉ −2 do số thực dấu phẩy động); inverse đúng như tính tay.

### 8.3. Ma trận suy biến, gần suy biến và dung sai tol

Xét `Aε = [[1, 1], [1, 1+ε]]`. Theo công thức, det(Aε) = ε. Với ε = 0, hai hàng trùng nhau, rank = 1, không có nghịch đảo. Khi ε khác 0, ma trận khả nghịch về toán học, nhưng với ε rất nhỏ, phép chia cho pivot nhỏ làm tăng độ nhạy với sai số.

| ε | det lý thuyết | det Gauss khi chạy | Rank khi chạy | Nghịch đảo khi chạy |
|---|---:|---:|---:|---|
| 0 | 0 | 0 | 1 | ValueError |
| 10⁻⁷ | 10⁻⁷ | ≈ 1.00000000066×10⁻⁷ | 2 | Tính được bằng cả hai phương pháp |
| 10⁻¹³ | 10⁻¹³ | 0 | 1 | ValueError theo dung sai |

Ở bản V2, ma trận được chia cho `scale = max(abs(A))` trước khi xét pivot. `determinant_gauss`, `inverse_gauss_jordan` và `inverse_adjugate` mặc định dùng `tol=1e-12`; `rank_gauss` mặc định dùng `tol=1e-10`. `inverse_adjugate` truyền tol của chính nó vào hàm kiểm tra hạng. Vì vậy kết luận hạng số học có thể phụ thuộc hàm và ngưỡng được chọn. Với ε = 10⁻¹³, giá trị định thức NumPy trong lần chạy là khoảng 9.992×10⁻¹⁴, không phải bằng 0 về mặt toán học; việc báo suy biến là quyết định số học của bản cài, không phải chứng minh ma trận suy biến chính xác. Khi cần tính trên ma trận điều kiện xấu, phải xem xét dung sai, độ chính xác và sai số dư, không tùy tiện giảm tol chỉ để tránh báo lỗi.

### 8.4. Thay scale từ 1 sang 10⁻¹⁴ và chạy regression

Chọn `B = [[2, 1], [1, 2]]`, `A = sB` với s khác 0.

- det(B) = 3, rank(B) = 2.
- B⁻¹ = (1/3)[[2, −1], [−1, 2]].
- det(sB) = s² det(B) = 3s²; rank(sB) = 2; (sB)⁻¹ = B⁻¹/s.

| Scale s | Định thức | Hạng | Nghịch đảo (xấp xỉ) |
|---|---:|---:|---|
| 1 | 3 | 2 | [[0.666667, −0.333333], [−0.333333, 0.666667]] |
| 10⁻¹⁴ | 3×10⁻²⁸ | 2 | [[6.666667×10¹³, −3.333333×10¹³], [−3.333333×10¹³, 6.666667×10¹³]] |

Cả hai phương pháp nghịch đảo trên V2 cho kết quả phù hợp với dự đoán. Ma trận có toàn bộ phần tử nhỏ chưa chắc suy biến; ở đây việc nhân với s không làm thay đổi hạng hay số điều kiện (theo chuẩn 2). Chuẩn hóa trước khử Gauss giúp không nhầm phần tử nhỏ do thang đo với pivot nhỏ tương đối. Kiểm tra `det` rất nhỏ bằng `atol=0, rtol=1e-6` trong regression để không chấp nhận kết quả sai bằng 0.

Chạy tại thư mục Chapter 1: `python -m pytest -q tests/test_numerical.py`.

Kết quả kiểm tra lại trong phiên soạn mục 8: `41 passed in 0.15s` (thời gian phụ thuộc máy). Đây là kết quả riêng file test số học, không phải số lượng toàn bộ suite.

### 8.5. Giải bài hồi quy tuyến tính 4 điểm và trường hợp x hằng

Dữ liệu trong `run_examples.py`: x = [0, 1, 2, 3], y = [1, 3, 4, 6]. Mô hình ŷ = w₀ + w₁x.

Ma trận thiết kế X = `[[1,0], [1,1], [1,2], [1,3]]`. Từ phương trình chuẩn (XᵀX)w = Xᵀy:

```text
XᵀX = [[4, 6], [6, 14]]
Xᵀy = [14, 29]ᵀ
```

Giải hệ:

- 4w₀ + 6w₁ = 14.
- 6w₀ + 14w₁ = 29.
- Lấy phương trình thứ hai trừ 1.5 lần phương trình đầu: 5w₁ = 8, suy ra w₁ = 1.6 và w₀ = 1.1.

Dự đoán ŷ = [1.1, 2.7, 4.3, 5.9]. Sai số y − ŷ = [−0.1, 0.3, −0.3, 0.1]. MSE = (0.01 + 0.09 + 0.09 + 0.01)/4 = 0.05.

Code `linear_regression_normal_equation` tự tạo X, gọi `transpose`, `multiply` và `solve_linear_system` để giải hệ, sau đó tính từng dự đoán và MSE; `np.linalg.lstsq` chỉ dùng làm Oracle trong test. Kết quả chạy trực tiếp: w = [1.1, 1.6], dự đoán như trên, MSE ≈ 0.05.

Nếu thay x = [2, 2, 2, 2], hai cột X phụ thuộc tuyến tính và XᵀX = `[[4,8],[8,16]]` có định thức 0. Chỉ xác định được tổ hợp w₀ + 2w₁ = trung bình y = 3.5, không có cặp hệ số duy nhất. Bản cài dùng Gauss–Jordan yêu cầu nghiệm duy nhất nên báo `ValueError: Hệ không có nghiệm duy nhất.` Điều này không đồng nghĩa bài bình phương bé nhất không có nghiệm; có vô số cặp hệ số tối ưu. Muốn chọn một nghiệm cụ thể cần phương pháp khác, ví dụ giả nghịch đảo, nằm ngoài phạm vi bài cài đặt này.

### 8.6. Phân tích prompt, lỗi AI và cách cải thiện kiểm thử

Theo `PROMPT_LOG.md`, phản hồi AI trước đó đã cung cấp bộ test Oracle với 119 test pass, nhưng chưa kiểm tra đủ trường hợp ma trận có điều kiện tốt và toàn bộ phần tử rất nhỏ. Đây là thiếu sót trong kiểm thử, không phải bằng chứng rằng tất cả thuật toán đã đúng.

Prompt thực tế được lưu trong nhật ký CH1-R01: `v thì file t đã nộp đc ch hay cần sửa và bổ sung gì k`. Sau yêu cầu rà soát này, vấn đề dung sai và trường hợp ma trận nhỏ được nhận diện. Prompt gốc của lượt tạo bộ 119 test chưa có bản nguyên văn đầy đủ, nên không dựng lại hoặc gán lỗi cho một câu prompt không có bằng chứng.

Oracle độc lập: dùng tính chất det(sB) = s²det(B), rank(sB) = rank(B), (sB)⁻¹ = B⁻¹/s, kết hợp `np.linalg.det`, `np.linalg.matrix_rank`, `np.linalg.inv` trong test. Theo log kiểm thử trước sửa, 6 regression test thất bại; sau sửa dung sai và mở rộng suite, 160 test đã pass ở phiên V2. Riêng file `tests/test_numerical.py` được chạy lại ở phiên hiện tại cho 41 pass.

Cải thiện kiểm thử: thêm trường hợp scale rất nhỏ và rất lớn, ma trận suy biến và gần suy biến; kiểm tra giá trị bằng Oracle chứ không chỉ shape; chọn atol phù hợp với thang đo, kiểm tra tích AA⁻¹ ≈ I. Các dữ liệu ngẫu nhiên dùng seed cố định để có thể tái lập.

Bài học: prompt sinh test cần nêu rõ thang đo, điều kiện số học, Oracle và sai số chấp nhận; không dùng số test pass làm bằng chứng duy nhất. Một prompt cải tiến có thể yêu cầu kiểm tra B và sB ở s = 10⁻¹⁴, so sánh với công thức lý thuyết và dùng atol = 0 cho định thức nhỏ. Đây là đề xuất, không phải prompt đã gửi trong lần sinh mã ban đầu.

### 8.7. Tổng kết Quality Gate 2

Qua việc phân tích công thức toán học, giải thích mã nguồn và đối chiếu với các ví dụ thực nghiệm, tài liệu làm rõ những nội dung sau:

- Nguyên lý hoạt động của các thuật toán ma trận và định thức.
- Vai trò của kỹ thuật chọn pivot trong việc đảm bảo ổn định số học.
- Ảnh hưởng của dung sai đối với ma trận suy biến và gần suy biến.
- Sự tương ứng giữa công thức toán học và mã nguồn Python.
- Phương pháp kiểm chứng kết quả thông qua Oracle độc lập.
- Khả năng ứng dụng đại số tuyến tính vào bài toán hồi quy tuyến tính trong Machine Learning.

Các nội dung trên là cơ sở để đánh giá mức độ hiểu thuật toán, tính đúng đắn của phương pháp cài đặt và khả năng vận dụng kiến thức vào thực tế.