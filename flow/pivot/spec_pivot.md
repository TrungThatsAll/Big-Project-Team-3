# SPEC – Pilot (Mục A7): Nhân hai ma trận (`matrix_multiply`)

> **Mục đích:** Chạy thử nghiệm trọn vẹn vòng lặp 9 bước của quy trình Vibe Coding trên một bài toán nhỏ để kiểm chứng tính vận hành của `RULES.md`, `prompt_templates.md`, `checklist.md` và cấu trúc `pytest` trước khi triển khai 6 chương[cite: 1, 7].

## 1. Mục tiêu và phạm vi
Tự cài đặt hàm nhân hai ma trận thực $C = A \cdot B$ bằng Python thuần và cấu trúc mảng cơ bản của NumPy, sau đó đối chiếu kết quả với toán tử chuẩn `@` (Oracle) và kiểm tra các trường hợp biên[cite: 1, 7, 12].

## 2. Quy ước và Ràng buộc kỹ thuật
- **Môi trường:** Python 3.10+, NumPy (chỉ dùng `np.ndarray`, `np.zeros`, `np.asarray` để quản lý mảng và kiểm tra kích thước)[cite: 7, 12].
- **Hàm bị cấm trong `pilot/src/`:** Tuyệt đối không dùng `@`, `np.dot`, `np.matmul`, `np.einsum`, `scipy.linalg.*`[cite: 4, 7, 12].
- **Kiểu dữ liệu & Tính bất biến:** Chuyển đổi đầu vào sang `np.float64` trên bản sao (`copy=True`), tuyệt đối không làm biến đổi (`mutate`) hai ma trận gốc $A$ và $B$[cite: 7, 12].
- **Ngưỡng sai số kiểm thử:** `atol=1e-8`, `rtol=1e-6`[cite: 10, 12].

## 3. Đặc tả hàm

| Thuộc tính | Chi tiết đặc tả |
| :--- | :--- |
| **Tên hàm** | `matrix_multiply(A: np.ndarray, B: np.ndarray) -> np.ndarray` |
| **Công thức toán** | Với $A \in \mathbb{R}^{m \times n}$ và $B \in \mathbb{R}^{n \times p}$, ma trận tích $C = A \cdot B \in \mathbb{R}^{m \times p}$ có phần tử:<br>$$C_{ij} = \sum_{k=0}^{n-1} A_{ik} \cdot B_{kj}, \quad \forall i \in \{0, \dots, m-1\},\; j \in \{0, \dots, p-1\}$$ |
| **Đầu vào (`Parameters`)** | - `A`: mảng 2D kiểu số thực, kích thước `(m, n)`.<br>- `B`: mảng 2D kiểu số thực, kích thước `(n, p)`. |
| **Đầu ra (`Returns`)** | - `C`: mảng 2D kiểu `np.float64`, kích thước `(m, p)`. |
| **Ngoại lệ (`Raises`)** | - `ValueError`: Nếu `A.ndim != 2` hoặc `B.ndim != 2`; hoặc số cột của $A$ khác số hàng của $B$ (`A.shape[1] != B.shape[0]`); hoặc mảng rỗng/chứa giá trị `NaN`/`inf`. |
| **Độ phức tạp** | Thời gian: $O(m \cdot n \cdot p)$ (hoặc $O(n^3)$ với ma trận vuông $n \times n$). Không gian phụ trợ: $O(m \cdot p)$. |

## 4. Oracle được chốt trước khi sinh mã (Quality Gate 1)

1. **Oracle 1 – Tính tay trên ma trận chữ nhật ($2 \times 3$ nhân $3 \times 2$):**
   $$A = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}, \quad B = \begin{bmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{bmatrix}$$
   - Tính tay:
     - $C_{00} = 1\cdot 7 + 2\cdot 9 + 3\cdot 11 = 7 + 18 + 33 = 58$
     - $C_{01} = 1\cdot 8 + 2\cdot 10 + 3\cdot 12 = 8 + 20 + 36 = 64$
     - $C_{10} = 4\cdot 7 + 5\cdot 9 + 6\cdot 11 = 28 + 45 + 66 = 139$
     - $C_{11} = 4\cdot 8 + 5\cdot 10 + 6\cdot 12 = 32 + 50 + 72 = 154$
   - Kết quả kỳ vọng: $C = \begin{bmatrix} 58 & 64 \\ 139 & 154 \end{bmatrix}$.

2. **Oracle 2 – Tính chất đại số:**
   - Nhân với ma trận đơn vị: $A \cdot I_n = A$ và $I_m \cdot A = A$.
   - Nhân với ma trận không: $A \cdot \mathbf{0}_{n \times p} = \mathbf{0}_{m \times p}$.

3. **Oracle 3 – Đối chiếu thư viện chuẩn (chỉ dùng trong `tests/`):**
   - Sinh cặp ma trận ngẫu nhiên $A \in \mathbb{R}^{4 \times 5}, B \in \mathbb{R}^{5 \times 3}$ với `np.random.default_rng(42)` và đối chiếu qua `np.allclose(matrix_multiply(A, B), A @ B, rtol=1e-6, atol=1e-8)`.

## 5. Trường hợp biên bắt buộc kiểm thử (Edge Cases)
- **Ma trận $1 \times 1$:** $A = [[3.0]], B = [[4.0]] \Rightarrow C = [[12.0]]$ (đảm bảo đầu ra vẫn giữ `ndim == 2`, shape `(1, 1)`).
- **Ma trận hàng nhân ma trận cột ($1 \times n$ nhân $n \times 1$):** Ra ma trận `(1, 1)` và ngược lại ($n \times 1$ nhân $1 \times n$) ra ma trận `(n, n)`.
- **Lệch chiều nhân:** $A$ shape `(2, 3)` nhân $B$ shape `(2, 3)` $\Rightarrow$ bắt buộc ném `ValueError` kèm thông báo chỉ rõ kích thước không khớp.
- **Sai số chiều (`ndim != 2`):** Truyền mảng 1D shape `(3,)` hoặc mảng 3D $\Rightarrow$ bắt buộc ném `ValueError`.
- **Tính bất biến:** Kiểm tra `np.array_equal(A, A_copy)` và `np.array_equal(B, B_copy)` sau khi gọi hàm.

## 6. Tiêu chí nghiệm thu (Definition of Done)
- **Gate 1 (Đặc tả & Oracle):** Hoàn tất file `spec.md` này trước khi gửi prompt cho AI[cite: 1, 12].
- **Gate 2 (Đọc & Hiểu mã):** Giải thích được cấu trúc 3 vòng lặp lồng nhau `i, j, k` tương ứng với phép nhân hàng $i$ của $A$ với cột $j$ của $B$[cite: 1, 12].
- **Gate 3 (Kiểm chứng):** Chạy lệnh `pytest` ở thư mục gốc, pass 100% tối thiểu 5 test case (2 chuẩn, 2 biên, 1 ngẫu nhiên seed 42), lưu nhật ký vào `PROMPT_LOG.md` và commit lên nhánh Git[cite: 1, 10, 12].