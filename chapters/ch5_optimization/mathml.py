import numpy as np
from scipy.optimize import linprog
from itertools import product
from chapters.ch2_vector_spaces.src.ch2_pca import symmetric_eigh
from chapters.ch5_optimization.src.models import transportation_standard_form

# ==============================================================================
# BÀI 1: BÀI TOÁN NHÀ XUẤT BẢN (QUY HOẠCH TUYẾN TÍNH)
# ==============================================================================
def solve_transportation_lp(
    supply: np.ndarray,
    demand: np.ndarray,
    cost_matrix: np.ndarray,
    tol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Giải min sum(c_ij*x_ij), cung <= s và cầu = d; dùng dạng chuẩn LP.

    Parameters
    ----------
    supply (m,), demand (n,), cost_matrix (m,n), tol float

    Returns
    -------
    allocation (m,n), chi phí float

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    Phụ thuộc HiGHS; dựng ma trận O((m+n)*m*n).
    """
    s = np.array(supply, dtype=np.float64, copy=True)
    d = np.array(demand, dtype=np.float64, copy=True)
    c_mat = np.array(cost_matrix, dtype=np.float64, copy=True)

    if s.ndim != 1 or d.ndim != 1 or c_mat.ndim != 2:
        raise ValueError("supply và demand phải là mảng 1D; cost_matrix phải là mảng 2D.")

    m, n = c_mat.shape
    if not m or not n or not all(np.isfinite(z).all() for z in (s, d, c_mat)) or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Dữ liệu vận tải không hợp lệ.")
    if s.shape[0] != m or d.shape[0] != n:
        raise ValueError("Kích thước không khớp.")

    if np.any(s < 0) or np.any(d < 0) or np.any(c_mat < 0):
        raise ValueError("Tồn kho, đơn hàng và đơn giá vận chuyển không được âm.")

    if np.sum(s) + tol < np.sum(d):
        raise ValueError("Tổng tồn kho nhỏ hơn tổng nhu cầu đơn hàng, bài toán vô nghiệm.")

    c, A_eq, b_eq, shape = transportation_standard_form(s, d, c_mat)
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not res.success or not np.allclose(A_eq @ res.x, b_eq, atol=1e-8) or np.any(res.x < -tol):
        raise ValueError("Bài toán vô nghiệm hoặc nghiệm không khả thi.")
    allocation = res.x.reshape(shape)[:, :n].copy()
    min_cost = float(res.fun)
    return allocation, min_cost

# ==============================================================================
# BÀI 2: KIỂM TRA TÍNH LỒI CỦA TẬP HỢP VÀ HÀM SỐ
# ==============================================================================
def _det_basic(mat: np.ndarray, tol: float = 1e-12) -> float:
    """Định thức bằng khử Gauss có pivot.

    Parameters
    ----------
    mat (n,n), tol float

    Returns
    -------
    float, tích pivot có dấu

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    O(n^3).
    """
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
    """Kiểm tra a^T(t*u+(1-t)*v)<=b.

    Parameters
    ----------
    a,u,v (n,), b,t,tol float

    Returns
    -------
    bool, giá trị vế trái float

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    O(n).
    """
    a_vec = np.array(a, dtype=np.float64, copy=True)
    u_vec = np.array(u, dtype=np.float64, copy=True)
    v_vec = np.array(v, dtype=np.float64, copy=True)

    if a_vec.ndim != 1 or u_vec.ndim != 1 or v_vec.ndim != 1:
        raise ValueError("a, u, v phải là các vector 1 chiều.")
    if not (a_vec.shape == u_vec.shape == v_vec.shape):
        raise ValueError("Kích thước của a, u, v phải bằng nhau.")
    if a_vec.size == 0:
        raise ValueError("Vector không được rỗng.")
    if not all(np.isfinite(z).all() for z in (a_vec, u_vec, v_vec)) or not np.isfinite([b,t,tol]).all() or tol <= 0:
        raise ValueError("Dữ liệu nửa không gian không hữu hạn.")
    if t < 0 or t > 1.0:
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
    """Kiểm tra Hessian PSD; trả thêm các định thức con đầu để tham khảo PD.

    Parameters
    ----------
    H (n,n) đối xứng, tol float

    Returns
    -------
    bool, minors (n,)

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    O(n^4) tính các minors, cộng Jacobi Ch2.
    """
    H_mat = np.array(H, dtype=np.float64, copy=True)
    if H_mat.ndim != 2 or H_mat.shape[0] != H_mat.shape[1] or H_mat.shape[0] == 0:
        raise ValueError("Ma trận Hesse H phải là ma trận vuông 2D khác rỗng.")

    if not np.isfinite(H_mat).all() or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Hessian hoặc tol không hợp lệ.")
    if not np.allclose(H_mat, H_mat.T, atol=tol, rtol=0):
        raise ValueError("Ma trận Hesse H phải là ma trận đối xứng.")

    n = H_mat.shape[0]
    minors = np.zeros(n, dtype=np.float64)
    for k in range(1, n + 1):
        minors[k - 1] = _det_basic(H_mat[:k, :k], tol=tol)

    # Sylvester leading minors only diagnose PD; PSD requires eigenvalues.
    eigenvalues, _ = symmetric_eigh((H_mat + H_mat.T) / 2)
    return bool(np.min(eigenvalues) >= -tol), minors

# ==============================================================================
# BÀI 3: BÀI TOÁN CẮT VẬT LIỆU (MILP)
# ==============================================================================
def solve_cutting_stock_milp(
    L: float,
    lengths: np.ndarray,
    demands: np.ndarray,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Giữ API cũ; DP nguyên chính xác, không cắt vượt nhu cầu.

    Parameters
    ----------
    L : float, chiều dài thanh chuẩn
    lengths, demands : array_like, shape (n,), nhu cầu nguyên không âm
    tol : float, dung sai
    Returns
    -------
    patterns, counts, waste : ndarray (p,n), ndarray (p,), float
    Raises
    ------
    ValueError
        Đầu vào sai hoặc vượt giới hạn DP (200000 trạng thái, 20 triệu lượt).
    Complexity
    ----------
    O(S*P*n) thời gian, O(S+P*n) bộ nhớ, S=prod(d_i+1).
    """
    L = float(L)
    lengths = np.array(lengths, dtype=float, copy=True)
    demands = np.array(demands, dtype=float, copy=True)
    if lengths.ndim != 1 or not lengths.size or demands.shape != lengths.shape or not np.isfinite([L,tol]).all() or tol <= 0 or not np.isfinite(lengths).all() or not np.isfinite(demands).all() or L<=0 or np.any(lengths<=0) or np.any(demands<0) or np.any(np.abs(demands-np.rint(demands))>tol):
        raise ValueError("Chiều dài hoặc nhu cầu nguyên không hợp lệ.")
    if np.any(lengths>L+tol):
        raise ValueError("Có đoạn cần cắt dài hơn thanh chuẩn L.")
    d=tuple(int(v) for v in np.rint(demands))
    from math import prod
    states=prod(v+1 for v in d)
    if states>200000:
        raise ValueError("Bài toán vượt giới hạn trạng thái DP.")
    if not any(d):
        return np.zeros((0,len(d))),np.zeros(0),0.
    caps=[min(v,int(np.floor((L+tol)/ell))) for v,ell in zip(d,lengths)]
    patterns=[p for p in product(*(range(c,-1,-1) for c in caps)) if any(p) and np.dot(p,lengths)<=L+tol]
    if states*len(patterns)>20_000_000:
        raise ValueError("Bài toán vượt giới hạn tính toán DP.")
    zero=(0,)*len(d); dp={zero:0}; choice={}
    for r in product(*(range(v+1) for v in d)):
        if r==zero: continue
        best=sum(r)+1; idx=-1
        for i,p in enumerate(patterns):
            if all(a<=b for a,b in zip(p,r)):
                prev=tuple(b-a for a,b in zip(p,r))
                candidate=dp[prev]+1
                if candidate<best: best,idx=candidate,i
        if idx<0: raise ValueError("Bài toán cắt vật liệu vô nghiệm.")
        dp[r]=best; choice[r]=idx
    counts=np.zeros(len(patterns)); r=d
    while r!=zero:
        i=choice[r]; counts[i]+=1
        r=tuple(b-a for a,b in zip(patterns[i],r))
    waste=float(dp[d]*L-np.dot(d,lengths))
    return np.array(patterns,dtype=float),counts,max(0.,waste)

# ==============================================================================
# BÀI 4: KHOẢNG CÁCH NGẮN NHẤT TỚI ĐA GIÁC LỒI (QP)
# ==============================================================================
def polygon_to_halfspaces(vertices: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Đổi đa giác lồi 2D thành Gx<=h, kiểm mọi đỉnh trên mỗi nửa mặt phẳng.

    Parameters
    ----------
    vertices (n,2), tol float

    Returns
    -------
    G (n,2), h (n,)

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    O(n^2).
    """
    verts = np.array(vertices, dtype=np.float64, copy=True)
    if verts.ndim != 2 or verts.shape[1] != 2 or verts.shape[0] < 3:
        raise ValueError("Đa giác phải có ít nhất 3 đỉnh trong không gian 2D.")

    if not np.isfinite(verts).all() or not np.isfinite(tol) or tol<=0:
        raise ValueError("Đa giác không hợp lệ.")
    n=verts.shape[0]
    if any(np.hypot(*(verts[i]-verts[j]))<=tol for i in range(n) for j in range(i)):
        raise ValueError("Đa giác có đỉnh trùng.")
    shifted=verts-verts[0]
    area2=float(np.sum(shifted[:,0]*np.roll(shifted[:,1],-1)-shifted[:,1]*np.roll(shifted[:,0],-1)))
    if abs(area2)<=tol:
        raise ValueError("Đa giác không lồi hoặc suy biến.")
    orientation=1 if area2>0 else -1
    A_mat=[]; b_vec=[]
    for i in range(n):
        edge=verts[(i+1)%n]-verts[i]
        normal=orientation*np.array([edge[1],-edge[0]])/np.hypot(*edge)
        b=float(normal@verts[i])
        if np.any((verts-verts[i])@normal>tol):
            raise ValueError("Đa giác không lồi hoặc tự cắt.")
        A_mat.append(normal); b_vec.append(b)
    return np.array(A_mat, dtype=np.float64), np.array(b_vec, dtype=np.float64)

def closest_point_on_convex_polygon(
    A: np.ndarray,
    vertices: np.ndarray,
    tol: float = 1e-9,
) -> tuple[np.ndarray, float]:
    """Chiếu A lên đa giác lồi: nếu ngoài, tìm chiếu gần nhất trên từng cạnh.

    Parameters
    ----------
    A (2,), vertices (n,2), tol float

    Returns
    -------
    điểm (2,), khoảng cách float

    Raises
    ------
    ValueError
        Đầu vào hoặc điều kiện toán học không hợp lệ.

    Complexity
    ----------
    O(n^2) kiểm đa giác, O(n) chiếu.
    """
    A_pt = np.array(A, dtype=float, copy=True)
    verts = np.array(vertices, dtype=float, copy=True)
    if A_pt.shape!=(2,) or not np.isfinite(A_pt).all() or not np.isfinite(tol) or tol<=0:
        raise ValueError("Điểm hoặc tol không hợp lệ.")
    A_mat,b_vec=polygon_to_halfspaces(verts)
    if np.all(A_mat@A_pt<=b_vec+tol):
        return A_pt.copy(),0.
    best=None; distance=float('inf')
    for p,q in zip(verts,np.roll(verts,-1,axis=0)):
        e=q-p
        t=np.clip((A_pt-p)@e/(e@e),0.,1.)
        candidate=p+t*e
        dist=float(np.hypot(*(candidate-A_pt)))
        if dist<distance:
            best,distance=candidate,dist
    return best,distance
