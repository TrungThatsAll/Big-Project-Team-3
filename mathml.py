import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds, minimize

# ==============================================================================
# BÀI 1: BÀI TOÁN NHÀ XUẤT BẢN (QUY HOẠCH TUYẾN TÍNH)
# ==============================================================================
def solve_transportation_lp(
    supply: np.ndarray,
    demand: np.ndarray,
    cost_matrix: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    s = np.array(supply, dtype=np.float64, copy=True)
    d = np.array(demand, dtype=np.float64, copy=True)
    c_mat = np.array(cost_matrix, dtype=np.float64, copy=True)

    if s.ndim != 1 or d.ndim != 1 or c_mat.ndim != 2:
        raise ValueError("supply và demand phải là mảng 1D; cost_matrix phải là mảng 2D.")

    m, n = c_mat.shape
    if s.shape[0] != m or d.shape[0] != n:
        raise ValueError("Kích thước không khớp.")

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
        raise ValueError("Bài toán vô nghiệm.")

    allocation = res.x.reshape((m, n))
    allocation[np.abs(allocation) < tol] = 0.0
    min_cost = float(res.fun)
    return allocation, min_cost

# ==============================================================================
# BÀI 2: KIỂM TRA TÍNH LỒI CỦA TẬP HỢP VÀ HÀM SỐ
# ==============================================================================
def _det_basic(mat: np.ndarray, tol: float = 1e-12) -> float:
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
# BÀI 3: BÀI TOÁN CẮT VẬT LIỆU (MILP)
# ==============================================================================
def solve_cutting_stock_milp(
    L: float,
    lengths: np.ndarray,
    demands: np.ndarray,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:
    L = float(L)
    lengths = np.array(lengths, dtype=np.float64, copy=True)
    demands = np.array(demands, dtype=np.float64, copy=True)

    if L <= 0 or np.any(lengths <= 0) or np.any(demands < 0):
        raise ValueError("Chiều dài thanh chuẩn, đoạn cắt phải dương và nhu cầu không âm.")
    if np.any(lengths > L + tol):
        raise ValueError("Có đoạn cần cắt dài hơn thanh chuẩn L.")

    n = len(lengths)
    min_len = float(np.min(lengths))
    patterns = []

    def generate_patterns(idx: int, current_pattern: list[int], remaining_L: float) -> None:
        if idx == n:
            if sum(current_pattern) > 0 and remaining_L < min_len - tol:
                patterns.append(current_pattern.copy())
            return
        max_k = int(np.floor((remaining_L + tol) / lengths[idx]))
        for count in range(max_k, -1, -1):
            current_pattern.append(count)
            generate_patterns(idx + 1, current_pattern, remaining_L - count * lengths[idx])
            current_pattern.pop()

    generate_patterns(0, [], L)
    patterns_mat = np.array(patterns, dtype=np.float64)
    num_patterns = len(patterns_mat)

    wastes = L - patterns_mat @ lengths
    c = np.full(num_patterns, L, dtype=np.float64) + wastes * 1e-6

    constraints_eq = LinearConstraint(patterns_mat.T, lb=demands, ub=demands)
    integrality = np.ones(num_patterns)
    bounds = Bounds(lb=0.0, ub=np.inf)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints_eq)
    if not res.success:
        constraints_ub = LinearConstraint(patterns_mat.T, lb=demands, ub=np.inf)
        res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints_ub)
        if not res.success:
            raise ValueError("Bài toán cắt vật liệu vô nghiệm.")
        counts = np.round(res.x)
        min_waste = float(np.sum(counts) * L - np.dot(lengths, demands))
    else:
        counts = np.round(res.x)
        min_waste = float(np.sum(counts * wastes))

    return patterns_mat, counts, min_waste

    counts = np.round(res.x)
    min_waste = float(np.sum(counts * wastes))
    return patterns_mat, counts, min_waste

    

    counts = np.round(res.x)
    min_waste = float(np.sum(counts) * L - np.dot(lengths, demands))
    return patterns_mat, counts, min_waste

# ==============================================================================
# BÀI 4: KHOẢNG CÁCH NGẮN NHẤT TỚI ĐA GIÁC LỒI (QP)
# ==============================================================================
def polygon_to_halfspaces(vertices: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(vertices, dtype=np.float64, copy=True)
    if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
        raise ValueError("Đa giác phải có ít nhất 3 đỉnh trong không gian 2D.")

    n = verts.shape[0]
    # Kiểm tra tính lồi của đa giác qua tích có hướng các cạnh liên tiếp
    signs = []
    for i in range(n):
        p0 = verts[i]
        p1 = verts[(i + 1) % n]
        p2 = verts[(i + 2) % n]
        e1 = p1 - p0
        e2 = p2 - p1
        cross = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(cross) > tol:
            signs.append(1 if cross > 0 else -1)

    if len(set(signs)) > 1 or len(signs) == 0:
        raise ValueError("Đa giác đầu vào bị lõm (không lồi).")

    centroid = np.mean(verts, axis=0)
    A_mat = []
    b_vec = []

    for i in range(n):
        p1 = verts[i]
        p2 = verts[(i + 1) % n]
        edge = p2 - p1
        normal = np.array([edge[1], -edge[0]], dtype=np.float64)
        norm_len = np.linalg.norm(normal)
        if norm_len > tol:
            normal /= norm_len
        b = float(np.dot(normal, p1))
        if np.dot(normal, centroid) > b:
            normal = -normal
            b = -b
        A_mat.append(normal)
        b_vec.append(b)

    return np.array(A_mat, dtype=np.float64), np.array(b_vec, dtype=np.float64)

def closest_point_on_convex_polygon(
    A: np.ndarray,
    vertices: np.ndarray,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    A_pt = np.array(A, dtype=np.float64, copy=True)
    verts = np.array(vertices, dtype=np.float64, copy=True)
    A_mat, b_vec = polygon_to_halfspaces(verts)

    if np.all(A_mat @ A_pt <= b_vec + tol):
        return A_pt.copy(), 0.0

    def obj(x: np.ndarray) -> float:
        diff = x - A_pt
        return float(0.5 * np.dot(diff, diff))

    def jac(x: np.ndarray) -> np.ndarray:
        return x - A_pt

    constraints = {
        "type": "ineq",
        "fun": lambda x: b_vec - A_mat @ x,
        "jac": lambda x: -A_mat,
    }
    res = minimize(
        obj,
        np.mean(verts, axis=0),
        jac=jac,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12},
    )

    m_star = res.x
    min_dist = float(np.linalg.norm(m_star - A_pt))
    return m_star, min_dist
