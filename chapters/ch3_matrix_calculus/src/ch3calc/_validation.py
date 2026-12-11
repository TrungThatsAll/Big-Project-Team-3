"""Kiểm tra dữ liệu thực hữu hạn, dùng chung để tránh NaN và broadcasting."""
import numpy as np


def finite_array(value: object, name: str) -> np.ndarray:
    """Chuyển sang float64; từ chối mảng rỗng/NaN/Inf/phức. O(số phần tử)."""
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError(f'{name} phải là số thực')
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} phải là dữ liệu số thực') from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} phải không rỗng và hữu hạn')
    return arr


def scalar_value(value: object, name: str = 'f(x)') -> float:
    """Giá trị hàm vô hướng hữu hạn, shape (). O(1)."""
    arr = finite_array(value, name)
    if arr.ndim != 0:
        raise ValueError(f'{name} phải là vô hướng')
    return float(arr)
