"""Mô hình LP, QP và ML. Chỉ solver LP/QP là ngoại lệ RULES."""
from typing import Callable
import numpy as np
from scipy.optimize import linprog, minimize


def transportation_standard_form(supply: np.ndarray,demand: np.ndarray,cost: np.ndarray, *, allow_shortage: bool = False) -> tuple[np.ndarray,np.ndarray,np.ndarray,tuple[int,int]]:
    """Vận tải Ax=b, x>=0; thêm điểm thu/phát giả khi mất cân bằng.

    Parameters
    ----------
    supply : array_like, (m,)
    demand : array_like, (n,)
    cost : array_like, (m,n)
    allow_shortage : bool
        True cho mô hình vận tải mở S<R, thêm điểm phát giả chi phí 0.
        False giữ hợp đồng giao đủ hàng (bài nhà xuất bản).
    Returns
    -------
    c, A, b, shape : tuple
        c=(m*n',), A=(m+n',m*n'), b=(m+n',), shape=(m,n').
    Raises
    ------
    ValueError
        Shape sai, số âm, cung thiếu hoặc dữ liệu không hữu hạn.
    Complexity
    ----------
    O((m+n')*m*n') bộ nhớ và thời gian tạo ma trận.
    """
    s,d,c=(np.array(z,dtype=float,copy=True) for z in (supply,demand,cost))
    if s.ndim!=1 or d.ndim!=1 or not s.size or not d.size or c.shape!=(s.size,d.size) or any(not np.isfinite(z).all() or np.any(z<0) for z in (s,d,c)):
        raise ValueError('Dữ liệu vận tải không hợp lệ')
    gap=float(s.sum()-d.sum())
    if gap < -1e-10:
        if not allow_shortage:
            raise ValueError('Cung thiếu: không thể giao đủ hàng thật')
        s=np.append(s,-gap); c=np.vstack([c,np.zeros(d.size)])
    if gap>1e-10:
        d=np.append(d,gap); c=np.column_stack([c,np.zeros(s.size)])
    m,n=c.shape; A=np.zeros((m+n,m*n))
    for i in range(m): A[i,i*n:(i+1)*n]=1
    for j in range(n): A[m+j,j::n]=1
    return c.ravel(),A,np.concatenate([s,d]),(m,n)


def basic_lp() -> tuple[np.ndarray,float]:
    """Max 3x+2y, x+y<=4,x<=2,y<=3,x,y>=0; dạng chuẩn 3 slack.

    Returns
    -------
    x : ndarray, (2,)
    value : float
    Raises
    ------
    ValueError
        Solver thất bại hoặc nghiệm không khả thi.
    Complexity
    ----------
    Mô hình cố định 5 biến; phụ thuộc solver HiGHS.
    """
    A=np.column_stack([[[1,1],[1,0],[0,1]],np.eye(3)])
    b=np.array([4,2,3]); c=np.array([-3,-2,0,0,0])
    res=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    if not res.success or not np.allclose(A@res.x,b,atol=1e-8) or np.any(res.x< -1e-8):
        raise ValueError('LP không khả thi hoặc solver thất bại')
    return res.x[:2],float(-res.fun)


def regression_loss(X: np.ndarray,y: np.ndarray) -> Callable:
    """Tạo loss ||Xw-y||²/(2m) cho hồi quy tuyến tính.

    Parameters
    ----------
    X : array_like, (m,n)
    y : array_like, (m,)
    Returns
    -------
    callable
        w (n,) -> scalar.
    Raises
    ------
    ValueError
        Dữ liệu hoặc w sai shape, không hữu hạn.
    Complexity
    ----------
    O(m*n) mỗi lần tính loss.
    """
    X,y=(np.array(z,dtype=float,copy=True) for z in (X,y))
    if X.ndim!=2 or not X.size or y.shape!=(X.shape[0],) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError('Dữ liệu hồi quy không hợp lệ')
    def loss(w: np.ndarray) -> float:
        """Loss bình phương trung bình chia 2; w (n,) -> float; ValueError nếu sai shape; O(m*n)."""
        w=np.array(w,dtype=float,copy=True)
        if w.shape!=(X.shape[1],) or not np.isfinite(w).all(): raise ValueError('w không hợp lệ')
        r=X@w-y
        return float(r@r/(2*y.size))
    return loss


class CVXOPTUnavailable(ImportError):
    """Native CVXOPT is missing or cannot load its shared libraries."""


def _qp_inputs(a, G, h):
    """Copy and validate projection problem inputs."""
    a,G,h=(np.array(z,dtype=float,copy=True) for z in (a,G,h))
    if a.ndim!=1 or not a.size or G.ndim!=2 or not G.shape[0] or G.shape[1]!=a.size or h.shape!=(G.shape[0],) or any(not np.isfinite(z).all() for z in (a,G,h)):
        raise ValueError('Dữ liệu QP không hợp lệ')
    return a,G,h


def closest_polyhedron_cvxopt(a: np.ndarray,G: np.ndarray,h: np.ndarray) -> np.ndarray:
    """Min 1/2||x-a||² với Gx<=h bằng CVXOPT (P=I,q=-a).

    Parameters
    ----------
    a : array_like, (n,)
    G : array_like, (m,n)
    h : array_like, (m,)
    Returns
    -------
    ndarray, (n,)
    Raises
    ------
    ValueError
        Dữ liệu không hợp lệ hoặc solver không optimal/không khả thi.
    ImportError
        CVXOPT chưa cài.
    Complexity
    ----------
    Phụ thuộc solver QP interior-point và kích thước m,n.
    """
    a,G,h=_qp_inputs(a,G,h)
    try:
        from cvxopt import matrix, solvers
    except (ImportError, OSError) as exc:
        raise CVXOPTUnavailable('CVXOPT unavailable; run setup_portable.py --require-cvxopt.') from exc
    result=solvers.qp(matrix(np.eye(a.size), tc='d'),matrix(-a, tc='d'),matrix(G, tc='d'),matrix(h, tc='d'),options={'show_progress':False,'abstol':1e-10,'reltol':1e-10,'feastol':1e-10})
    if result['status']!='optimal': raise ValueError(f"QP không optimal: {result['status']}")
    x=np.asarray(result['x']).ravel()
    if not np.isfinite(x).all() or np.any(G@x>h+1e-7): raise ValueError('QP không khả thi')
    return x



def closest_polyhedron(a: np.ndarray, G: np.ndarray, h: np.ndarray, *, backend: str = 'auto') -> tuple[np.ndarray, str]:
    """Project onto Gx<=h; return (solution, actual backend name).

    auto tries CVXOPT and uses SciPy SLSQP only if CVXOPT cannot import.
    cvxopt is strict; scipy explicitly selects the portable alternative.
    Solver failure is never silently hidden by switching solvers.
    """
    a,G,h=_qp_inputs(a,G,h)
    if backend not in ('auto','cvxopt','scipy'):
        raise ValueError('Unknown QP backend')
    if backend != 'scipy':
        try:
            return closest_polyhedron_cvxopt(a,G,h), 'cvxopt'
        except CVXOPTUnavailable:
            if backend == 'cvxopt':
                raise
    # Find a feasible initial point without assuming a is inside the polyhedron.
    feasible=linprog(np.zeros(a.size), A_ub=G, b_ub=h,
                     bounds=[(None,None)]*a.size, method='highs')
    if not feasible.success:
        raise ValueError(f'QP feasibility check failed: {feasible.message}')
    if np.all(G@a<=h):
        return a.copy(), 'scipy'
    result=minimize(lambda x: float((x-a)@(x-a)/2), feasible.x,
                    jac=lambda x: x-a,
                    constraints=[{'type':'ineq','fun':lambda x:h-G@x,'jac':lambda x:-G}],
                    method='SLSQP',options={'ftol':1e-12,'maxiter':1000})
    x=np.asarray(result.x,dtype=float)
    if not result.success or not np.isfinite(x).all() or np.any(G@x>h+1e-7):
        raise ValueError(f'QP SciPy failed: {result.message}')
    return x, 'scipy'
