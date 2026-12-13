from itertools import product
import numpy as np
from scipy.optimize import linprog

# ==============================================================================
# BÀI 1: BÀI TOÁN NHÀ XUẤT BẢN (QUY HOẠCH TUYẾN TÍNH)
# ==============================================================================
def solve_transportation_lp(
    supply: np.ndarray,
    demand: np.ndarray,
    cost_matrix: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Giải bài toán vận tải tuyến tính (Quy hoạch tuyến tính)."""
    s = np.array(supply, dtype=np.float64, copy=True)
    d = np.array(demand, dtype=np.float64, copy=True)
    c_mat = np.array(cost_matrix, dtype=np.float64, copy=True)

    if s.ndim != 1 or d.ndim != 1 or c_mat.ndim != 2:
        raise ValueError("supply và demand phải là mảng 1D; cost_matrix phải là mảng 2D.")

    m, n = c_mat.shape
    if s.shape[0] != m or d.shape[0] != n:
        raise ValueError(f"Kích thước không khớp: cost_matrix ({m}, {n}), supply ({s.shape[0]},), demand ({d.shape[0]},).")

    if np.any(s < -tol) or np.any(d < -tol) or np.any(c_mat < -tol):
        raise ValueError("Tồn kho, đơn hàng và đơn giá vận chuyển không được âm.")

    if np.sum(s) + tol < np.sum(d):
        raise ValueError("Tổng tồn kho nhỏ hơn tổng nhu cầu đơn hàng, bài toán vô nghiệm.")

    num_vars = m * n
    c = c_mat.flatten()

    A_ub = np.zeros((m, num_vars), dtype=np.float64)
    for i in range(m):
        A_ub[i, i * n : (i + 1) * n] = 1.0
    b_ub = s

    A_eq = np.zeros((n, num_vars), dtype=np.float64)
    for j in range(n):
        A_eq[j, j::n] = 1.0
    b_eq = d

    bounds = [(0.0, None) for _ in range(num_vars)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if not res.success:
        raise ValueError(f"Không tìm thấy nghiệm tối ưu: {res.message}")

    allocation = res.x.reshape((m, n))
    allocation[np.abs(allocation) < tol] = 0.0
    min_cost = float(res.fun)

    return allocation, min_cost

# ==============================================================================
# BÀI 2: KIỂM TRA TÍNH LỒI CỦA TẬP HỢP VÀ HÀM SỐ
# ==============================================================================
def _det_basic(mat: np.ndarray, tol: float = 1e-12) -> float:
    """Hàm phụ trợ tính định thức bằng khử Gauss có chọn trục."""
    A = np.array(mat, dtype=np.float64, copy=True)
    n = A.shape[0]
    det = 1.0
    for i in range(n):
        pivot_row = i + int(np.argmax(np.abs(A[i:, i])))
        if abs(A[pivot_row, i]) < tol:
            return 0.0
        if pivot_row != i:
            A[[i, pivot_row]] = A[[pivot_row, i]]
            det = -det
        det *= A[i, i]
        for j in range(i + 1, n):
            factor = A[j, i] / A[i, i]
            A[j, i:] -= factor * A[i, i:]
    return float(det)

def verify_halfspace_convexity(
    a: np.ndarray,
    b: float,
    u: np.ndarray,
    v: np.ndarray,
    t: float,
    tol: float = 1e-10,
) -> tuple[bool, float]:
    """Kiểm tra tổ hợp lồi của hai điểm trong nửa không gian D = {x : a^T x <= b}."""
    a_vec = np.array(a, dtype=np.float64, copy=True)
    u_vec = np.array(u, dtype=np.float64, copy=True)
    v_vec = np.array(v, dtype=np.float64, copy=True)

    if a_vec.ndim != 1 or u_vec.ndim != 1 or v_vec.ndim != 1:
        raise ValueError("a, u, v phải là các vector 1 chiều.")
    if not (a_vec.shape == u_vec.shape == v_vec.shape):
        raise ValueError("Kích thước của a, u, v phải bằng nhau.")
    if a_vec.size == 0:
        raise ValueError("Vector không được rỗng.")
    if t < -tol or t > 1.0 + tol:
        raise ValueError("Tham số t phải nằm trong đoạn [0, 1].")

    if np.sum(a_vec * u_vec) > b + tol or np.sum(a_vec * v_vec) > b + tol:
        raise ValueError("Điểm đầu vào u hoặc v không thuộc nửa không gian D.")

    z_vec = t * u_vec + (1.0 - t) * v_vec
    lhs_value = float(np.sum(a_vec * z_vec))
    is_in_set = bool(lhs_value <= b + tol)
    return is_in_set, lhs_value

def check_quadratic_convexity(
    H: np.ndarray,
    tol: float = 1e-10,
) -> tuple[bool, np.ndarray]:
    """Kiểm tra tính lồi chặt của hàm bậc hai dựa trên tiêu chuẩn Sylvester cho ma trận Hesse."""
    H_mat = np.array(H, dtype=np.float64, copy=True)
    if H_mat.ndim != 2 or H_mat.shape[0] != H_mat.shape[1] or H_mat.shape[0] == 0:
        raise ValueError("Ma trận Hesse H phải là ma trận vuông 2D khác rỗng.")

    if not np.allclose(H_mat, H_mat.T, atol=tol):
        raise ValueError("Ma trận Hesse H phải là ma trận đối xứng.")

    n = H_mat.shape[0]
    minors = np.zeros(n, dtype=np.float64)
    for k in range(1, n + 1):
        minors[k - 1] = _det_basic(H_mat[:k, :k], tol=tol)

    is_strictly_convex = bool(np.all(minors > tol))
    return is_strictly_convex, minors

# ==============================================================================
# BÀI 3: BÀI TOÁN CẮT VẬT LIỆU (QUY HOẠCH TUYẾN TÍNH NGUYÊN)
# ==============================================================================
def solve_cutting_stock_milp(
    stock_length: float,
    piece_lengths: np.ndarray,
    piece_demands: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Giải bài toán cắt vật liệu 1 chiều bằng Quy hoạch tuyến tính nguyên (MILP)."""
    lengths = np.array(piece_lengths, dtype=np.float64, copy=True)
    demands = np.array(piece_demands, dtype=np.float64, copy=True)

    if lengths.ndim != 1 or demands.ndim != 1 or lengths.shape != demands.shape:
        raise ValueError("piece_lengths và piece_demands phải là mảng 1D cùng kích thước.")
    if lengths.size == 0:
        raise ValueError("Danh sách đoạn cần cắt không được rỗng.")
    if stock_length <= tol or np.any(lengths <= tol):
        raise ValueError("Chiều dài thanh chuẩn và các đoạn cắt phải dương.")
    if np.any(lengths > stock_length + tol):
        raise ValueError("Tồn tại đoạn cần cắt dài hơn thanh vật liệu chuẩn.")
    if np.any(demands < -tol) or not np.allclose(demands, np.round(demands), atol=tol):
        raise ValueError("Số lượng yêu cầu (piece_demands) phải là số nguyên không âm.")

    min_piece = float(np.min(lengths))
    max_counts = [int(np.floor((stock_length + tol) / l)) for l in lengths]

    valid_patterns = []
    wastes = []
    for combo in product(*(range(c + 1) for c in max_counts)):
        used_len = float(np.sum(np.array(combo, dtype=np.float64) * lengths))
        waste = stock_length - used_len
        if -tol <= waste < min_piece - tol:
            valid_patterns.append(combo)
            wastes.append(max(0.0, waste))

    if not valid_patterns:
        raise ValueError("Không sinh được phương án cắt hợp lệ nào.")

    patterns = np.array(valid_patterns, dtype=np.float64)
    c = np.array(wastes, dtype=np.float64)
    A_eq = patterns.T
    b_eq = np.round(demands)

    bounds = [(0.0, None) for _ in range(len(valid_patterns))]
    integrality = np.ones(len(valid_patterns), dtype=int)

    res = linprog(
        c,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        integrality=integrality,
        method="highs",
    )

    if not res.success:
        raise ValueError(f"Không tìm thấy nghiệm nguyên tối ưu: {res.message}")

    counts = np.round(res.x).astype(np.float64)
    min_waste = float(np.sum(c * counts))
    return patterns, counts, min_waste

# ==============================================================================
# BÀI 4: KHOẢNG CÁCH NGẮN NHẤT TỚI ĐA GIÁC LỒI (QUY HOẠCH TOÀN PHƯƠNG)
# ==============================================================================
def polygon_to_halfspaces(
    vertices: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Chuyển danh sách đỉnh đa giác lồi thành hệ bất đẳng thức Gx <= h."""
    pts = np.array(vertices, dtype=np.float64, copy=True)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("vertices phải là mảng 2D kích thước (m, 2) với m >= 3.")

    m = pts.shape[0]
    G = np.zeros((m, 2), dtype=np.float64)
    h = np.zeros(m, dtype=np.float64)

    for i in range(m):
        p1 = pts[i]
        p2 = pts[(i + 1) % m]
        edge = p2 - p1
        if np.hypot(edge[0], edge[1]) < tol:
            raise ValueError("Tồn tại hai đỉnh liên tiếp trùng nhau.")
        normal = np.array([edge[1], -edge[0]], dtype=np.float64)
        G[i] = normal
        h[i] = float(np.sum(normal * p1))

    for i in range(m):
        vals = np.sum(G * pts[i], axis=1)
        if np.any(vals > h + tol):
            raise ValueError("Các đỉnh không tạo thành đa giác lồi ngược chiều kim đồng hồ.")

    return G, h

def closest_point_on_convex_polygon(
    point: np.ndarray,
    vertices: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 5000,
) -> tuple[np.ndarray, float]:
    """Tìm điểm M* thuộc đa giác lồi D gần điểm A nhất (Quy hoạch toàn phương)."""
    A = np.array(point, dtype=np.float64, copy=True)
    if A.ndim != 1 or A.shape[0] != 2:
        raise ValueError("point phải là vector 1 chiều có kích thước (2,).")

    G, h = polygon_to_halfspaces(vertices, tol=tol)
    m = G.shape[0]

    norms = np.hypot(G[:, 0], G[:, 1])
    G_norm = G / norms[:, None]
    h_norm = h / norms

    if np.all(np.sum(G_norm * A, axis=1) <= h_norm + tol):
        return A.copy(), 0.0

    x = A.copy()
    increments = np.zeros((m, 2), dtype=np.float64)

    for _ in range(max_iter):
        x_prev = x.copy()
        for i in range(m):
            y = x - increments[i]
            violation = float(np.sum(G_norm[i] * y)) - h_norm[i]
            if violation > 0.0:
                proj = y - violation * G_norm[i]
            else:
                proj = y
            increments[i] = proj - y
            x = proj

        max_violation = float(np.max(np.sum(G_norm * x, axis=1) - h_norm))
        step_diff = float(np.hypot(x[0] - x_prev[0], x[1] - x_prev[1]))
        if max_violation <= tol and step_diff <= tol:
            break

    min_dist = float(np.hypot(x[0] - A[0], x[1] - A[1]))
    return x, min_dist
        
