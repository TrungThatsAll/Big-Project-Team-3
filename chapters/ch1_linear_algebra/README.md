# Chương 1 – Ma trận và Định thức

Cài đặt từ đầu 20 hàm công khai, có kiểm thử độc lập, ví dụ bài giảng, hai bài tự đặt và thí nghiệm định thức/điều kiện. Phần tự cài dùng Python 3.10+ và NumPy cơ bản, không gọi solver có sẵn.

## Chạy trên Windows (PowerShell)
Từ thư mục repo nhóm:

```powershell
cd chapters\ch1_linear_algebra
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\..\requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run_examples.py
.\.venv\Scripts\python.exe benchmark_ch1.py
```

Linux/macOS: `python3 -m venv .venv`, dùng `.venv/bin/python` thay cho đường dẫn Python trên. Chạy test từ thư mục chương. Không upload `.venv`, cache hoặc `.pyc` lên GitHub.

## Thành phần
- `src/ch1.py`: 20 hàm công khai và hàm kiểm tra dữ liệu nội bộ; API giữ nguyên tên hàm. Số thực float64, riêng liên hợp/Hermitian hỗ trợ complex128.
- `tests/`: test gốc, 100 ca oracle theo từng hàm, 8 kiểm tra shape bổ sung, regression và kiểm thử bài tập.
- `spec.md`, `analysis.md`: đặc tả, oracle, phân tích và câu hỏi phản biện.
- `run_examples.py`: 7 nhóm ví dụ (có hai bài tự đặt).
- `benchmark_ch1.py`, `results/`: số liệu CSV và hình PNG tái lập; chạy lại sẽ cập nhật số liệu.
- `PROMPT_LOG.md`, `prompts.md`, `FLOW_EXECUTION.md`, `TEST_RESULT.md`: nhật ký có phân biệt prompt thực và prompt mẫu, tiến độ nghiệm thu và kết quả kiểm thử.

## Giới hạn
Dung sai pivot tương đối với max(abs(A)); gần suy biến cực độ có thể bị từ chối theo dung sai dù khả nghịch về toán học. Định thức có thể vượt miền biểu diễn float64; Laplace/phụ hợp chỉ dùng ma trận nhỏ; hồi quy phương trình chuẩn cần thiết kế có hạng đầy đủ và điều kiện hợp lý. Không dùng dữ liệu thật riêng tư.

## Nghiệm thu
Bản này đã qua kiểm thử cục bộ, chưa phải xác nhận Gate 2. Người học phải tự đọc, giải thích và duyệt spec/oracle; cần ghi prompt thực tế còn thiếu và commit theo quy tắc nhóm. Không thay đổi `flow/`, `mathml.py` hay chương khác.

## Bản V2 – giữ nguyên cấu trúc Chapter 1
- `giai_thich_code.md`: giải thích từng hàm, công thức, ví dụ tính tay, Oracle, độ phức tạp, giới hạn và câu hỏi vấn đáp.
- `CHECKLIST_CH1.md`: 11 tiêu chí theo checklist chung; các mục cần sinh viên xác nhận vẫn để trống.
- `results/baseline_original.txt`, `regression_before_fix.txt`, `regression_after_fix.txt`: đầu ra kiểm thử đã lưu của vòng sửa trước, phân biệt với lần chạy V2.
- `PROMPT_LOG.md`: thêm các prompt thực tế phiên V2, không thay thế log phiên đầu nếu chưa có bằng chứng.

Không đổi cấu trúc sang Chapter 3; giữ `src/ch1.py`, `tests/`, `results/`, các script như bản trước. Requirements gộp chung ở `requirements.txt` tại gốc repo.
