"""Chương trình chạy Pilot (Mục A7): Nhân hai ma trận qua terminal.

Luồng thực thi: Nhập input (ma trận A, B) -> Gọi `matrix_multiply` từ `mathml.py`
-> In kết quả ra terminal.
"""

from __future__ import annotations

import numpy as np

from mathml_pivot import matrix_multiply


def input_matrix(name: str) -> np.ndarray:
    """Đọc một ma trận thực 2D từ người dùng qua terminal.

    Parameters
    ----------
    name : str
        Tên hiển thị của ma trận (ví dụ: 'A', 'B').

    Returns
    -------
    np.ndarray
        Ma trận 2D kiểu `np.float64` do người dùng nhập.
    """
    while True:
        try:
            dims = input(
                f"Nhập kích thước ma trận {name} (số_hàng số_cột, ví dụ: 2 3): "
            ).strip().split()
            if len(dims) != 2:
                raise ValueError("Cần nhập đúng 2 số nguyên dương (số hàng và số cột).")
            rows, cols = int(dims[0]), int(dims[1])
            if rows <= 0 or cols <= 0:
                raise ValueError("Số hàng và số cột phải lớn hơn 0.")
            break
        except ValueError as err:
            print(f"[Lỗi kích thước] {err} Vui lòng nhập lại.")

    matrix_rows: list[list[float]] = []
    print(f"Nhập các phần tử của ma trận {name} ({rows} hàng, mỗi hàng {cols} số cách nhau bởi dấu cách):")
    for i in range(rows):
        while True:
            try:
                raw_values = input(f"  Hàng {i + 1}: ").strip().split()
                if len(raw_values) != cols:
                    raise ValueError(
                        f"Hàng {i + 1} cần đúng {cols} số, nhưng nhận được {len(raw_values)} số."
                    )
                row = [float(x) for x in raw_values]
                matrix_rows.append(row)
                break
            except ValueError as err:
                print(f"  [Lỗi dữ liệu] {err} Vui lòng nhập lại hàng {i + 1}.")

    return np.array(matrix_rows, dtype=np.float64)


def main() -> None:
    """Hàm điều phối chính: nhận input, gọi `matrix_multiply` và xuất kết quả."""
    print("=== PILOT (MỤC A7): NHÂN HAI MA TRẬN C = A * B ===")
    print("Chọn chế độ:")
    print("  1. Tự nhập ma trận A và B từ bàn phím")
    print("  2. Chạy ví dụ mẫu (Oracle 1: A 2x3, B 3x2)")

    choice = input("Nhập lựa chọn (1 hoặc 2, mặc định 1): ").strip() or "1"

    if choice == "2":
        A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        B = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=np.float64)
    else:
        A = input_matrix("A")
        B = input_matrix("B")

    print("\n--- ĐẦU VÀO ---")
    print(f"Ma trận A (shape={A.shape}):\n{A}")
    print(f"Ma trận B (shape={B.shape}):\n{B}")

    try:
        C = matrix_multiply(A, B)
    except ValueError as err:
        print(f"\n[LỖI TÍNH TOÁN] {err}")
        return

    print("\n--- KẾT QUẢ (OUTPUT) ---")
    print(f"Ma trận tích C = A * B (shape={C.shape}, dtype={C.dtype}):")
    print(C)


if __name__ == "__main__":
    main()
