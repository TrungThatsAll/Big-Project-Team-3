"""Kiểm tra dữ liệu thực hữu hạn, dùng chung để tránh NaN và broadcasting."""
import numpy as np


def finite_array(value: object, name: str) -> np.ndarray:
    """Chuyển sang float64; từ chối mảng rỗng/NaN/Inf/phức. O(số phần tử).

    Parameters
    ----------
    value : array_like, shape bất kỳ; số thực hữu hạn, không rỗng
        Tham số theo công thức ở trên.
    name : str, tên dùng trong thông báo lỗi
        Nhãn đầu vào trong thông báo lỗi.

    Returns
    -------
    ndarray, cùng shape, float64 độc lập

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(N) với N phần tử.
    """
    try:
        raw = np.asarray(value)
        if np.iscomplexobj(raw):
            raise ValueError(f'{name} phải là số thực')
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} phải là dữ liệu số thực') from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} phải không rỗng và hữu hạn')
    return arr


def scalar_value(value: object, name: str = 'f(x)') -> float:
    """Giá trị hàm vô hướng hữu hạn, shape (). O(1).

    Parameters
    ----------
    value : float hoặc scalar array, shape (), hữu hạn
        Tham số theo công thức ở trên.
    name : str, tên dùng trong thông báo lỗi
        Nhãn đầu vào trong thông báo lỗi.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        Đầu vào sai shape, kiểu hoặc không hữu hạn; hoặc vi phạm điều kiện của công thức.

    Complexity
    ----------
    O(1) với đầu vào hợp lệ.
    """
    arr = finite_array(value, name)
    if arr.ndim != 0:
        raise ValueError(f'{name} phải là vô hướng')
    return float(arr)
