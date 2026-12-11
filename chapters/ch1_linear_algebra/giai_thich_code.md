# Giải thích mã nguồn – Chương 1: Ma trận và Định thức

Tài liệu trình bày cơ sở toán học, cách cài đặt và kết quả kiểm chứng các thuật toán trong `src/ch1.py` (Chapter 1, bản V2). Các phép toán được tự cài đặt bằng Python và NumPy cơ bản. Kết quả được đối chiếu với ví dụ tính tay và các Oracle độc lập trong thư mục `tests/`. Quá trình sử dụng AI và sửa lỗi được ghi trong `PROMPT_LOG.md`.

## 1. Tổ chức mã nguồn và quy ước

| Thành phần | Chức năng |
|---|---|
| `src/ch1.py` | Cài đặt 20 hàm chính và hàm hỗ trợ `_matrix`. |
| `tests/test_ch1.py` | Kiểm thử ban đầu. |
| `tests/test_ch1_oracles.py` | Đối chiếu từng hàm với Oracle độc lập. |
| `tests/test_numerical.py` | Kiểm tra dung sai, lỗi số học và các trường hợp hồi quy. |
| `run_examples.py` | Chạy 7 nhóm bài tập minh họa. |
| `benchmark_ch1.py` | So sánh thời gian tính định thức và khảo sát sai số nghịch đảo. |
| `results/` | Lưu số liệu, biểu đồ và kết quả thực nghiệm. |

Trong Python, chỉ số hàng và cột bắt đầu từ 0. Ma trận $A$ có $m$ hàng, $n$ cột được biểu diễn bằng mảng hai chiều có `shape = (m, n)`. Dữ liệu thực được chuyển sang `float64`; riêng chuyển vị liên hợp và kiểm tra Hermitian hỗ trợ `complex128` để không làm mất phần ảo.

Các hàm nhận dạng ma trận sử dụng dung sai tuyệt đối mặc định $10^{-10}$. Với thuật toán khử Gauss, dung sai được xét trên ma trận đã chuẩn hóa theo phần tử có trị tuyệt đối lớn nhất. Ngưỡng mặc định là $10^{-12}$, riêng `rank_gauss` dùng $10^{-10}$.

### Hàm hỗ trợ `_matrix(A, complex_ok=False)`

Hàm này chuẩn bị dữ liệu trước khi thực hiện các phép toán. `np.asarray` chuyển dữ liệu sang mảng; `ndim` kiểm tra đầu vào có hai chiều hay không. `np.iscomplexobj` giúp phát hiện số phức, còn `np.isfinite` loại dữ liệu chứa NaN hoặc vô cực.

Việc sử dụng `np.array(..., copy=True)` tạo một bản sao của ma trận. Nhờ đó, các thao tác đổi hàng và khử phần tử không làm thay đổi dữ liệu ban đầu. Ví dụ, `[[1, 2]]` là đầu vào hợp lệ, trong khi `[1, 2]` không phải ma trận hai chiều và sẽ gây `ValueError`.

Chi phí kiểm tra và sao chép là $O(mn)$ về thời gian và bộ nhớ.

## 2. Các phép toán ma trận

### 2.1. Chuyển vị – `transpose(A)`

Chuyển vị là phép đổi vị trí hàng và cột: $b_{ji}=a_{ij}$. Ma trận đầu vào có kích thước $m\times n$, đầu ra có kích thước $n\times m$.

Sau khi kiểm tra đầu vào, chương trình cấp phát `out` với kích thước `(n, m)`. Hai vòng lặp duyệt qua các phần tử của ma trận và thực hiện phép gán `out[j, i] = a[i, j]`.

Ví dụ:

```text
A = [[1, 2, 3],     Aᵀ = [[1, 4],
     [4, 5, 6]]           [2, 5],
                          [3, 6]]
```

Kết quả được đối chiếu với `A.T` và tính chất chuyển vị hai lần thu được ma trận ban đầu. Thuật toán có độ phức tạp $O(mn)$, áp dụng được cho cả ma trận chữ nhật.

### 2.2. Chuyển vị liên hợp – `conjugate_transpose(A)`

Đối với ma trận phức, chuyển vị liên hợp vừa đổi hàng thành cột vừa lấy liên hợp của từng phần tử:

$$b_{ji}=\overline{a_{ij}}.$$

Cách duyệt phần tử tương tự `transpose`, nhưng giá trị gán vào `out[j, i]` là `np.conjugate(a[i, j])`. Hàm sử dụng `complex_ok=True` và chọn kiểu dữ liệu đủ chứa số phức.

Ví dụ, `[[1+2j, 3]]` có chuyển vị liên hợp là `[[1-2j], [3]]`. Oracle là `A.conj().T`. Độ phức tạp $O(mn)$.

### 2.3. Cộng ma trận – `add(A, B)`

Hai ma trận chỉ cộng được khi có cùng kích thước. Công thức là $c_{ij}=a_{ij}+b_{ij}$.

Chương trình kiểm tra `a.shape != b.shape` trước khi cấp phát ma trận kết quả. Hai vòng lặp cộng các phần tử tương ứng. Kiểm tra kích thước giúp tránh trường hợp NumPy tự broadcasting khi hai mảng có chiều không phù hợp với phép cộng ma trận.

```text
[[1, 2], [3, 4]] + [[2, 0], [1, 2]] = [[3, 2], [4, 6]]
```

Oracle sử dụng phép cộng mảng `A + B` trên dữ liệu cùng kích thước. Hàm báo `ValueError` nếu kích thước không khớp. Độ phức tạp $O(mn)$.

### 2.4. Nhân ma trận – `multiply(A, B)`

Cho $A\in\mathbb{R}^{m\times n}$ và $B\in\mathbb{R}^{n\times p}$, tích $C=AB$ có kích thước $m\times p$:

$$c_{ij}=\sum_{k=0}^{n-1}a_{ik}b_{kj}.$$

Đoạn lệnh chính:

```python
for i in range(m):
    for j in range(p):
        total = 0.0
        for k in range(n):
            total += a[i, k] * b[k, j]
        out[i, j] = total
```

Vòng `i` chọn hàng của A, vòng `j` chọn cột của B, còn vòng `k` tính tổng các tích tương ứng. `total` phải được đặt lại bằng 0 khi bắt đầu tính mỗi ô. Trước khi thực hiện, hàm kiểm tra số cột của A bằng số hàng của B.

Ví dụ, với `A = [[1, 2], [3, 4]]` và `B = [[2, 0], [1, 2]]`, tích thu được là `[[4, 4], [10, 8]]`. Phần tử đầu tiên bằng $1\times2+2\times1=4$.

Độ phức tạp $O(mnp)$. Phép nhân không dùng `@`, `np.dot` hoặc `np.matmul` trong mã nguồn tự cài. Toán tử `@` chỉ được dùng làm Oracle trong kiểm thử.

### 2.5. Lũy thừa ma trận – `matrix_power(A, k)`

Hàm tính $A^k$ với A vuông và k là số nguyên không âm. Khi $k=0$, kết quả là ma trận đơn vị $I$.

Thay vì nhân liên tiếp k lần, chương trình sử dụng bình phương nhanh. `result` bắt đầu bằng I, `base` là bản sao của A và `exp` lưu số mũ còn lại. Nếu `exp` lẻ, nhân `result` với `base`. Sau đó chia nguyên `exp` cho 2 và bình phương `base` nếu vẫn còn số mũ. Các phép nhân đều gọi lại `multiply` đã cài đặt.

Ví dụ: $A=\operatorname{diag}(2,-3)$ thì $A^4=\operatorname{diag}(16,81)$.

Oracle là `np.linalg.matrix_power`. Hàm từ chối ma trận không vuông, số mũ âm, số không nguyên và kiểu `bool`. Độ phức tạp $O(n^3\log(k+1)+n^2)$; bộ nhớ $O(n^2)$.

## 3. Nhận dạng các dạng ma trận

Các hàm trong phần này trả về `True` hoặc `False`. Với ma trận tam giác, chéo, đối xứng và Hermitian, đầu vào phải vuông để thỏa định nghĩa. Dạng bậc thang có thể là ma trận chữ nhật. Các hàm có tham số `tol` đều kiểm tra dung sai hữu hạn và không âm.

### 3.1. Ma trận vuông – `is_square(A)`

Ma trận vuông có số hàng bằng số cột. Hàm so sánh `a.shape[0] == a.shape[1]` sau khi kiểm tra dữ liệu.

Ví dụ `[[1, 2], [3, 4]]` trả về `True`, còn `[[1, 2, 3]]` trả về `False`. Oracle là phép so sánh hai chiều của `shape`. Phép so sánh tốn $O(1)$, nhưng toàn bộ hàm tốn $O(mn)$ do kiểm tra và sao chép dữ liệu.

### 3.2. Ma trận tam giác trên – `is_upper_triangular(A, tol)`

Ma trận tam giác trên có các phần tử phía dưới đường chéo chính bằng 0. Vòng lặp chỉ kiểm tra vị trí $i>j$ bằng điều kiện `abs(a[i, j]) > tol`. Nếu gặp phần tử vi phạm, hàm trả về `False` ngay.

Ví dụ `[[1, 2], [0, 3]]` là ma trận tam giác trên. Oracle so với `np.triu(A)` bằng dung sai tuyệt đối. Độ phức tạp $O(n^2)$ với ma trận vuông.

### 3.3. Ma trận tam giác dưới – `is_lower_triangular(A, tol)`

Tương tự ma trận tam giác trên, nhưng phần cần kiểm tra là các phần tử phía trên đường chéo, tức $j>i$. Vòng lặp cột bắt đầu tại `i + 1`, nhờ đó không kiểm tra nhầm các phần tử trên đường chéo.

Ví dụ `[[1, 0], [4, 3]]` trả về `True`. Oracle sử dụng `np.tril(A)`. Độ phức tạp $O(n^2)$ với ma trận vuông.

### 3.4. Ma trận chéo – `is_diagonal(A, tol)`

Ma trận chéo vừa là ma trận tam giác trên vừa là ma trận tam giác dưới. Hàm tận dụng hai hàm đã xây dựng:

```python
return is_upper_triangular(A, tol) and is_lower_triangular(A, tol)
```

Ví dụ, `diag(2, 0, -1)` là ma trận chéo dù có một phần tử đường chéo bằng 0. Ma trận đơn vị là trường hợp đặc biệt có mọi phần tử đường chéo bằng 1. Oracle so sánh với `np.diag(np.diag(A))`. Độ phức tạp $O(n^2)$ với ma trận vuông.

### 3.5. Ma trận đối xứng – `is_symmetric(A, tol)`

Ma trận thực đối xứng thỏa $A=A^T$. Chương trình so sánh từng cặp phần tử `a[i, j]` và `a[j, i]`. Nếu chênh lệch tuyệt đối vượt `tol`, kết quả là `False`.

Ví dụ `[[2, 1], [1, 3]]` đối xứng, còn `[[2, 1], [0, 3]]` không đối xứng. Oracle là `np.allclose(A, A.T, atol=tol, rtol=0)`. Độ phức tạp $O(n^2)$ với ma trận vuông.

### 3.6. Ma trận Hermitian – `is_hermitian(A, tol)`

Ma trận Hermitian thỏa $A=A^H$, trong đó H là chuyển vị liên hợp. Khi kiểm tra, hàm so sánh `a[i, j]` với `np.conjugate(a[j, i])` thay vì chỉ đổi vị trí.

Ví dụ `[[2, 1+2j], [1-2j, 3]]` là Hermitian. Ma trận `[[1j]]` không thỏa vì phần tử đường chéo không phải số thực. Đối với ma trận thực, Hermitian tương đương đối xứng.

Oracle là `np.allclose(A, A.conj().T, atol=tol, rtol=0)`. Độ phức tạp $O(n^2)$ với ma trận vuông.

### 3.7. Ma trận bậc thang – `is_row_echelon(A, tol)`

Ma trận bậc thang có các hàng bằng 0 ở cuối, vị trí pivot của mỗi hàng khác 0 nằm bên phải pivot hàng trước và các phần tử dưới pivot bằng 0.

`prev` lưu vị trí pivot trước đó, `zero_seen` ghi nhận đã gặp hàng bằng 0. Danh sách `nz` chứa các cột có phần tử lớn hơn dung sai về trị tuyệt đối. Nếu một hàng khác 0 xuất hiện sau hàng 0, hoặc pivot không dịch sang phải, hàm trả về `False`. Hàm cũng kiểm tra phần tử phía dưới pivot.

Ví dụ `[[1, 2, 3], [0, 1, 4], [0, 0, 0]]` là ma trận bậc thang. Dạng này không bắt buộc pivot bằng 1 như dạng bậc thang rút gọn. Oracle kiểm tra độc lập vị trí phần tử khác 0 đầu tiên trên từng hàng và vị trí các hàng zero. Độ phức tạp $O(mn)$.

## 4. Định thức và hạng ma trận

### 4.1. Định thức Laplace – `determinant_laplace(A)`

Khai triển theo hàng đầu tiên:

$$\det(A)=\sum_{j=0}^{n-1}(-1)^j a_{0j}\det(M_{0j}),$$

trong đó $M_{0j}$ là ma trận con thu được khi bỏ hàng 0 và cột j.

Thuật toán sử dụng đệ quy. Với ma trận rỗng, định thức quy ước bằng 1; với ma trận $1\times1$, định thức bằng phần tử duy nhất; với ma trận $2\times2$, sử dụng công thức $ad-bc$. Khi kích thước lớn hơn, `np.delete` tạo từng ma trận con, sau đó cộng các định thức con với dấu luân phiên.

Ví dụ theo đề bài:

```text
A = [[1, 2, -1],
     [1, 2,  1],
     [2, 3,  0]]
```

Khai triển hàng đầu tiên cho kết quả $\det(A)=-3+4+1=2$.

Oracle là `np.linalg.det`. Do mỗi lần khai triển tạo thêm nhiều lời gọi đệ quy, độ phức tạp là $O(n!)$; bộ nhớ lưu các ma trận con trên một nhánh có thể đến $O(n^3)$. Phương pháp này phù hợp để minh họa công thức trên các ma trận nhỏ.

### 4.2. Định thức bằng khử Gauss – `determinant_gauss(A, tol)`

Khử Gauss đưa ma trận về dạng tam giác trên. Định thức bằng tích các phần tử trên đường chéo, có tính đến dấu khi đổi hàng.

Để giảm ảnh hưởng của thang đo, đặt $s=\max|a_{ij}|$ và $B=A/s$ với $s>0$. Khi đó:

$$\det(A)=s^n(-1)^q\prod_{i=0}^{n-1}u_{ii},$$

trong đó q là số lần đổi hàng và U là ma trận tam giác thu được từ B.

Chương trình tìm pivot có trị tuyệt đối lớn nhất trong phần cột chưa khử. Nếu cần đổi hàng, biến tích định thức đổi dấu. Sau đó, với mỗi hàng phía dưới, tính `factor = a[r, col] / pivot` và trừ bội tương ứng của hàng pivot. Tích pivot được lưu bằng `np.longdouble`, cuối cùng nhân lại $s^n$ rồi chuyển sang `float`.

Ví dụ `[[0, 1], [2, 3]]` cần đổi hàng một lần. Ma trận tam giác mới có tích đường chéo bằng 2, nên định thức ban đầu là −2. Nếu pivot không vượt dung sai, hàm trả 0 theo quy ước số học.

Oracle sử dụng `np.linalg.det` và tính chất $\det(AB)=\det(A)\det(B)$. Thuật toán có độ phức tạp $O(n^3)$, bộ nhớ $O(n^2)$.

### 4.3. Hạng ma trận – `rank_gauss(A, tol)`

Hạng ma trận bằng số pivot khác 0 sau khi đưa ma trận về dạng bậc thang. Khác với tính định thức, hàm này áp dụng được cho cả ma trận chữ nhật.

Biến `pivot_row` cho biết hàng tiếp theo dùng làm pivot, còn `rank` đếm số pivot hợp lệ. Sau khi chuẩn hóa ma trận, thuật toán duyệt từng cột. Nếu cột hiện tại không có pivot đủ lớn, chương trình bỏ qua cột đó. Nếu tìm được pivot, chương trình đổi hàng, khử phần phía dưới và tăng `rank` lên 1.

Ví dụ:

```text
[[1, 2, 1],      [[1, 2,  1],
 [2, 4, 0],  →    [0, 0, -2],
 [3, 6, 1]]       [0, 0,  0]]
```

Ma trận có hai pivot nên hạng bằng 2. Oracle sử dụng `np.linalg.matrix_rank` trên các trường hợp có điều kiện phù hợp và tính chất $\operatorname{rank}(sA)=\operatorname{rank}(A)$ khi $s\ne0$.

Độ phức tạp $O(mn\min(m,n))$, bộ nhớ $O(mn)$. Đối với ma trận gần suy biến, hạng số học có thể khác kết quả của Oracle do hai phương pháp sử dụng tiêu chí dung sai khác nhau.

## 5. Nghịch đảo và giải hệ phương trình

### 5.1. Nghịch đảo Gauss–Jordan – `inverse_gauss_jordan(A, tol)`

Phương pháp Gauss–Jordan tìm nghịch đảo thông qua ma trận mở rộng $[A\mid I]$. Sau các phép biến đổi sơ cấp, nếu vế trái trở thành I thì vế phải là $A^{-1}$.

Trong code, đặt $B=A/s$ rồi ghép B với ma trận đơn vị bằng `np.concatenate`. Mỗi cột được xử lý bằng cách chọn pivot lớn nhất, đổi hàng trên toàn bộ ma trận mở rộng, chia hàng pivot để pivot bằng 1 và khử tất cả các hàng còn lại. Cuối cùng, lấy n cột bên phải và chia cho s để thu được nghịch đảo của A.

Ví dụ, `A = [[2, 1], [1, 1]]` có nghịch đảo `[[1, -1], [-1, 2]]`. Có thể nhân hai ma trận để xác nhận kết quả bằng I.

Oracle là `np.linalg.inv` và tính chất $AA^{-1}\approx I$. Nếu ma trận không vuông hoặc không đủ pivot theo dung sai, hàm báo `ValueError`. Độ phức tạp $O(n^3)$, bộ nhớ $O(n^2)$.

### 5.2. Ma trận phần bù đại số – `cofactor_matrix(A)`

Phần bù đại số tại vị trí (i,j) được tính bằng:

$$C_{ij}=(-1)^{i+j}\det(M_{ij}).$$

Hai vòng lặp duyệt từng vị trí, tạo ma trận con bằng cách bỏ hàng i và cột j, sau đó gọi `determinant_laplace`. Với ma trận $1\times1$, phần bù đại số bằng 1.

Ví dụ, từ `A = [[1, 2], [3, 4]]` thu được `C = [[4, -3], [-2, 1]]`. Ma trận phụ hợp là $\operatorname{adj}(A)=C^T$, không phải C.

Oracle tính định thức từng ma trận con bằng thư viện chuẩn và đối chiếu công thức tính tay. Độ phức tạp $O(n^2(n-1)!)$ với $n\ge2$.

### 5.3. Nghịch đảo bằng ma trận phụ hợp – `inverse_adjugate(A, tol)`

Với ma trận khả nghịch:

$$A^{-1}=\frac{\operatorname{adj}(A)}{\det(A)}.$$

Bản cài đặt chuẩn hóa A thành B=A/s, kiểm tra `rank_gauss(b, tol)` bằng n, sau đó tính định thức B bằng Laplace. Nếu định thức tính được bằng 0 trong số học dấu phẩy động thì báo lỗi. Kết quả được tính bằng `transpose(cofactor_matrix(b)) / det / scale`.

Ví dụ, `A = [[1, 2], [3, 4]]` có định thức −2 và ma trận phụ hợp `[[4, -2], [-3, 1]]`. Chia từng phần tử cho −2 thu được `A⁻¹ = [[-2, 1], [1.5, -0.5]]`.

Oracle sử dụng `np.linalg.inv` và tích $AA^{-1}$. Độ phức tạp $O(n^2(n-1)!+n^3)$, cao hơn Gauss–Jordan đối với ma trận lớn. Phương pháp phụ hợp chủ yếu phù hợp cho các ví dụ nhỏ; phép tính định thức vẫn có thể mất chính xác khi ma trận rất gần suy biến.

### 5.4. Giải hệ tuyến tính – `solve_linear_system(A, b, tol)`

Hàm giải hệ $Ax=b$ với ma trận hệ số vuông và vế phải có kích thước `(n,)` hoặc `(n, 1)`. Chương trình kiểm tra dữ liệu hữu hạn và chuyển vector một chiều sang dạng cột trước khi ghép ma trận mở rộng $[A/s\mid b/s]$.

Các bước chọn pivot, đổi hàng, chuẩn hóa hàng pivot và khử hàng được thực hiện tương tự Gauss–Jordan. Sau khi khử xong, cột bên phải chứa nghiệm. Biến `was_vector` giúp trả kết quả đúng dạng vế phải ban đầu.

Ví dụ, hệ $2x+y=5$, $x+y=3$ có nghiệm $x=2$, $y=1$. Oracle là `np.linalg.solve` và nghiệm tính tay. Độ phức tạp $O(n^3)$, bộ nhớ $O(n^2)$.

Hàm chỉ giải hệ vuông có nghiệm duy nhất; không phân biệt hệ vô nghiệm và hệ có vô số nghiệm. Cả hai trường hợp không có nghiệm duy nhất đều bị từ chối. Đây là giới hạn của API hiện tại.

## 6. Ứng dụng Machine Learning

### 6.1. Hồi quy tuyến tính – `linear_regression_normal_equation(x, y)`

Mục tiêu là tìm mô hình $\hat y=w_0+w_1x$ sao cho tổng bình phương sai số nhỏ nhất:

$$L(w)=\sum_{i=1}^{n}(y_i-w_0-w_1x_i)^2.$$

Từ điều kiện đạo hàm bằng 0, thu được phương trình chuẩn:

$$(X^TX)w=X^Ty.$$

Trong đó X có hai cột: cột đầu gồm toàn số 1 và cột thứ hai chứa các giá trị x. Hàm kiểm tra hai vector đầu vào có cùng độ dài, tối thiểu hai quan sát và dữ liệu thực hữu hạn. Sau đó, chương trình gọi lại `transpose`, `multiply` và `solve_linear_system` để tìm hệ số. Giá trị dự đoán được tính từ hai hệ số và sai số MSE được tính bằng trung bình bình phương phần dư.

Với dữ liệu `x = [0, 1, 2, 3]`, `y = [1, 3, 4, 6]`, kết quả là $w_0=1.1$, $w_1=1.6$, MSE = 0.05. Chi tiết tính tay ở mục 8.4.

Oracle là `np.linalg.lstsq` trong file test. Khi x có các giá trị bằng nhau, ma trận thiết kế không đủ hạng cột và phương trình chuẩn không có nghiệm duy nhất; hàm báo `ValueError`.

Với mô hình hai tham số, thời gian và bộ nhớ tăng theo $O(n)$, trong đó n là số quan sát. Phương trình chuẩn có hạn chế về ổn định số học vì $\kappa_2(X^TX)=\kappa_2(X)^2$ khi X đủ hạng cột. Trong thực tế, QR hoặc SVD phù hợp hơn với dữ liệu có điều kiện xấu. Bài này sử dụng phương trình chuẩn để vận dụng các thuật toán tự cài đặt của Chapter 1. MSE là sai số trên tập dữ liệu huấn luyện, không phải sai số dự báo ngoài mẫu.

## 7. Kiểm thử và đánh giá kết quả

### 7.1. Phương pháp kiểm chứng

Mỗi hàm chính có các trường hợp kiểm thử với đáp án tính tay, tính chất toán học hoặc hàm NumPy độc lập. `test_independent_oracle` so sánh giá trị trả về với kết quả kỳ vọng; các trường hợp đầu vào sai sử dụng `pytest.raises(ValueError)`. Các test cũng đối chiếu dữ liệu trước và sau khi gọi hàm để phát hiện việc thay đổi mảng gốc.

Bộ kiểm thử gồm:

| Nhóm kiểm thử | Số ca |
|---|---:|
| Test ban đầu | 11 |
| Oracle theo 20 hàm (5 ca/hàm) | 100 |
| Kiểm tra đầu vào sai bổ sung | 8 |
| Kiểm thử số học và bài tập | 41 |
| **Tổng cộng** | **160** |

Các trường hợp ngẫu nhiên sử dụng seed cố định để có thể tái lập. Dung sai đối chiếu thường dùng `atol=1e-8`, `rtol=1e-6`, được điều chỉnh khi kiểm tra các đại lượng rất nhỏ.

Chạy toàn bộ test tại thư mục Chapter 1:

```bash
python -m pytest -q
```

Kết quả ghi trong `results/pytest_output.txt` của bản V2 là `160 passed in 0.35s`. Khi rà soát lại chính ZIP V2 để cập nhật tài liệu này, toàn bộ 160 test tiếp tục thành công (`0.31s`). Thời gian có thể thay đổi theo môi trường chạy. Các test xác nhận những trường hợp được kiểm tra, không bảo đảm thuật toán đúng cho mọi đầu vào.

### 7.2. So sánh thời gian Laplace và Gauss

Bảng sau trích từ `results/determinant_benchmark.csv` (đổi đơn vị sang mili giây và làm tròn):

| Kích thước | Laplace (ms) | Gauss (ms) | Tỷ số thời gian Laplace/Gauss |
|---:|---:|---:|---:|
| 2×2 | 0.0133 | 0.0224 | 0.60 |
| 4×4 | 0.1568 | 0.0214 | 7.31 |
| 6×6 | 6.5523 | 0.0701 | 93.44 |
| 8×8 | 494.1994 | 0.1996 | 2 475.55 |

![So sánh thời gian tính định thức](results/determinant_benchmark.png)

Với kích thước nhỏ, chi phí chuẩn bị và chọn pivot có thể khiến Gauss chậm hơn Laplace. Tuy nhiên, khi kích thước tăng, số lời gọi đệ quy của Laplace tăng rất nhanh. Trong lần đo được lưu, tại kích thước $8\times8$, Laplace mất khoảng 494.20 ms còn Gauss mất khoảng 0.20 ms. Điều này phù hợp với sự khác biệt giữa độ phức tạp $O(n!)$ và $O(n^3)$.

### 7.3. Lỗi số học và cách khắc phục

Bản cũ sử dụng ngưỡng tuyệt đối để xác định pivot hoặc định thức gần 0. Điều này có thể khiến ma trận có phần tử rất nhỏ bị nhận nhầm là suy biến dù vẫn khả nghịch.

Bản V2 chuẩn hóa ma trận theo giá trị tuyệt đối lớn nhất trước khi khử. Với nghịch đảo bằng ma trận phụ hợp, chương trình kiểm tra hạng số học thay vì so sánh trực tiếp trị tuyệt đối của định thức với một ngưỡng cố định. Bộ regression test kiểm tra cả thang đo lớn, nhỏ và ma trận gần suy biến.

Theo các log `results/regression_before_fix.txt` và `results/regression_after_fix.txt`, có 6 ca regression thất bại trước khi sửa và 6 ca đó đã được khắc phục. Nhật ký prompt, nguyên nhân và quá trình sửa được lưu tại `PROMPT_LOG.md`.

## 8. Phân tích và kiểm chứng thuật toán qua ví dụ

### 8.1. Phép nhân ma trận chữ nhật

```text
A = [[1, 2, 3],    B = [[ 7,  8],
     [4, 5, 6]]         [ 9, 10],
                        [11, 12]]
```

A có kích thước $2\times3$, B có kích thước $3\times2$ nên tích AB có kích thước $2\times2$.

- $c_{00}=1\times7+2\times9+3\times11=58$.
- $c_{01}=1\times8+2\times10+3\times12=64$.
- $c_{10}=4\times7+5\times9+6\times11=139$.
- $c_{11}=4\times8+5\times10+6\times12=154$.

Kết quả $AB=\begin{bmatrix}58&64\\139&154\end{bmatrix}$ khớp với kết quả chạy hàm `multiply`. Ví dụ cho thấy ba vòng lặp trong hàm thực hiện trực tiếp công thức tổng tích, không phụ thuộc vào phép nhân ma trận có sẵn.

### 8.2. Chọn pivot, đổi hàng và nghịch đảo

Xét $A=\begin{bmatrix}0&1\\2&3\end{bmatrix}$. Định thức tính tay bằng $0\times3-1\times2=-2$. Vì pivot đầu bằng 0, phải đổi hai hàng. Tích đường chéo của ma trận sau đổi hàng là 2; đổi hàng một lần làm đổi dấu định thức.

Các bước Gauss–Jordan trên ma trận gốc:

```text
[0  1 | 1  0]   Đổi R1, R2   [2  3 | 0  1]
[2  3 | 0  1]       →        [0  1 | 1  0]

R1 ← R1/2                    [1  1.5 | 0  0.5]
                             [0  1   | 1  0  ]

R1 ← R1 − 1.5 R2             [1  0 | -1.5  0.5]
                             [0  1 |  1    0  ]
```

Vậy $A^{-1}=\begin{bmatrix}-1.5&0.5\\1&0\end{bmatrix}$. Nhân A với nghịch đảo thu được I. Kết quả định thức chạy bằng Gauss là −1.9999999999999998, xấp xỉ −2 do sai số dấu phẩy động; nghịch đảo khớp với tính tay.

Code V2 thực hiện các bước tương tự trên ma trận đã chuẩn hóa. Chọn pivot lớn giúp tránh chia cho 0 hoặc số quá nhỏ và hạn chế khuếch đại sai số, nhưng không loại bỏ được mọi vấn đề của ma trận có điều kiện xấu.

### 8.3. Ma trận gần suy biến và ảnh hưởng của thang đo

Xét $A_\varepsilon=\begin{bmatrix}1&1\\1&1+\varepsilon\end{bmatrix}$. Định thức lý thuyết bằng $\varepsilon$. Khi $\varepsilon=0$, hai hàng phụ thuộc tuyến tính, hạng bằng 1. Khi $\varepsilon\ne0$, ma trận khả nghịch về mặt toán học, nhưng pivot nhỏ có thể gây mất ổn định số học.

| ε | Định thức lý thuyết | Định thức Gauss khi chạy | Hạng khi chạy | Nghịch đảo |
|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 1 | Báo lỗi |
| 10⁻⁷ | 10⁻⁷ | ≈ 1.00000000066 × 10⁻⁷ | 2 | Tính được |
| 10⁻¹³ | 10⁻¹³ | 0 | 1 | Báo lỗi theo dung sai |

Ở hàng cuối, NumPy tính định thức khoảng $9.992\times10^{-14}$. Việc bản tự cài báo suy biến là quyết định theo ngưỡng số học, không phải kết luận định thức toán học bằng 0.

![Khảo sát sai số nghịch đảo theo số điều kiện](results/conditioning.png)

Để phân biệt ma trận gần suy biến với ma trận chỉ có thang đo nhỏ, xét $B=\begin{bmatrix}2&1\\1&2\end{bmatrix}$ và $A=sB$, $s\ne0$.

$$\det(sB)=3s^2,\qquad \operatorname{rank}(sB)=2,\qquad (sB)^{-1}=\frac{1}{3s}\begin{bmatrix}2&-1\\-1&2\end{bmatrix}.$$

| Scale s | Định thức | Hạng | Phần tử đầu tiên của nghịch đảo |
|---:|---:|---:|---:|
| 1 | 3 | 2 | ≈ 0.666667 |
| 10⁻¹⁴ | 3 × 10⁻²⁸ | 2 | ≈ 6.666667 × 10¹³ |

Cả hai phương pháp nghịch đảo của V2 đều cho kết quả phù hợp với ví dụ này. Để không chấp nhận nhầm định thức sai bằng 0, test sử dụng `atol=0, rtol=1e-6` cho đại lượng rất nhỏ. Đây là điểm quan trọng khi thiết kế Oracle vì dung sai tuyệt đối thông thường có thể che khuất lỗi.

### 8.4. Hồi quy tuyến tính trên bốn điểm dữ liệu

Cho `x = [0, 1, 2, 3]`, `y = [1, 3, 4, 6]`. Ma trận thiết kế và các thành phần phương trình chuẩn là:

$$X=\begin{bmatrix}1&0\\1&1\\1&2\\1&3\end{bmatrix},\quad X^TX=\begin{bmatrix}4&6\\6&14\end{bmatrix},\quad X^Ty=\begin{bmatrix}14\\29\end{bmatrix}.$$

Hệ phương trình cần giải:

$$\begin{cases}4w_0+6w_1=14,\\6w_0+14w_1=29.\end{cases}$$

Lấy phương trình thứ hai trừ 1.5 lần phương trình đầu, thu được $5w_1=8$. Do đó $w_1=1.6$, thay vào phương trình đầu được $w_0=1.1$.

Mô hình cuối cùng là $\hat y=1.1+1.6x$.

| x | y thực tế | y dự đoán | Sai số y − ŷ |
|---:|---:|---:|---:|
| 0 | 1 | 1.1 | −0.1 |
| 1 | 3 | 2.7 | 0.3 |
| 2 | 4 | 4.3 | −0.3 |
| 3 | 6 | 5.9 | 0.1 |

$$\mathrm{MSE}=\frac{0.01+0.09+0.09+0.01}{4}=0.05.$$

Kết quả chạy `linear_regression_normal_equation` và Oracle `np.linalg.lstsq` phù hợp với tính tay. Nếu thay x bằng `[2, 2, 2, 2]` và giữ nguyên y, hai cột X phụ thuộc tuyến tính, dẫn đến $X^TX$ suy biến. Khi đó chỉ xác định được $w_0+2w_1=3.5$, có vô số nghiệm bình phương bé nhất nhưng không có cặp hệ số duy nhất. Bản cài Gauss–Jordan báo lỗi phù hợp với phạm vi giải hệ đã xác định.

### 8.5. Nhận xét chung

Các ví dụ trên thể hiện mối liên hệ giữa công thức toán học và cách tổ chức các vòng lặp trong chương trình. Kết quả kiểm chứng cho thấy việc chọn pivot, chuẩn hóa thang đo và sử dụng dung sai thích hợp có ảnh hưởng trực tiếp đến độ chính xác của thuật toán. Việc tái sử dụng các hàm nhân, chuyển vị và giải hệ trong bài hồi quy tuyến tính cũng minh họa cách kết hợp kiến thức đại số tuyến tính vào Machine Learning.

Điểm cần lưu ý trong quá trình kiểm thử là không chỉ đối chiếu kích thước hoặc số lượng test thành công mà phải kiểm tra giá trị toán học, trường hợp biên và độ ổn định số học. Các trường hợp điều kiện xấu vẫn là giới hạn của bản cài đặt hiện tại.
