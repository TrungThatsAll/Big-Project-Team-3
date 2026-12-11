# Chương 1 – Ma trận và Định thức

## Chạy trên Windows
Mở terminal tại thư mục `bai-tap-lon`:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
cd chapters\ch1_linear_algebra
py -m pytest -q
py run_examples.py
```

Nếu PowerShell chặn kích hoạt môi trường, có thể chạy trực tiếp `.venv\Scripts\python.exe -m pytest -q`.

## Thành phần
- `spec.md`: đặc tả và Oracle chốt trước khi code.
- `src/ch1.py`: thuật toán tự cài đặt.
- `tests/test_ch1.py`: kiểm thử với đáp án tính tay, tính chất bất biến và NumPy Oracle.
- `analysis.md`: giải thích thuật toán và giới hạn số học.
- `prompts.md`: prompt theo các bước Flow.
- `PROMPT_LOG.md`: nhật ký cần bổ sung bằng chứng AI thực tế.
