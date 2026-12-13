"""GD, Newton và Lagrange; không dùng solver tối ưu đóng gói."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from chapters.ch2_vector_spaces.src.ch2_cholesky import cholesky, solve_cholesky
from chapters.ch3_matrix_calculus.src.ch3calc import numerical_gradient, numerical_hessian, solve_gauss

@dataclass(frozen=True)
class Result:
    x: np.ndarray
    path: np.ndarray
    losses: np.ndarray
    grad_norms: np.ndarray
    converged: bool
    iterations: int


def _vector(x: np.ndarray) -> np.ndarray:
    """Vector hữu hạn không rỗng, bản sao float64; O(n). Raises ValueError."""
    a=np.array(x,dtype=float,copy=True)
    if a.ndim!=1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError('Cần vector thực hữu hạn không rỗng')
    return a


def _loss(f: Callable, x: np.ndarray) -> float:
    """f(x) scalar hữu hạn; ValueError nếu sai kiểu hoặc không hữu hạn; một lần gọi f."""
    y=np.asarray(f(x.copy()))
    if y.ndim!=0 or not np.isfinite(y):
        raise ValueError('Loss không hữu hạn hoặc không phải scalar')
    return float(y)


def _grad(f: Callable, grad: Callable | None, x: np.ndarray) -> np.ndarray:
    """Gradient cùng shape x, mặc định sai phân Ch3; O(n) lần gọi f; ValueError nếu sai."""
    g=_vector(numerical_gradient(f,x) if grad is None else grad(x.copy()))
    if g.shape!=x.shape:
        raise ValueError('Gradient sai kích thước')
    return g


def _armijo(f: Callable, x: np.ndarray, g: np.ndarray, p: np.ndarray, step: float) -> float:
    """Tìm alpha với f(x+alpha*p)<=f(x)+1e-4*alpha*g^Tp; tối đa 60 lần, ValueError khi thất bại."""
    base=_loss(f,x); slope=float(g@p)
    if slope>=0:
        raise ValueError('Hướng không giảm')
    for _ in range(60):
        try:
            if _loss(f,x+step*p)<=base+1e-4*step*slope:
                return step
        except ValueError:
            pass
        step*=.5
    raise ValueError('Backtracking không tìm được bước')


def gradient_descent(f: Callable, x0: np.ndarray, step: float=.1,
                     mode: str='fixed', momentum: float=0., max_iter: int=1000,
                     tol: float=1e-6, gradient: Callable | None=None) -> Result:
    """GD: v=beta*v-alpha*g, x<-x+v; ba chế độ bước. Cờ hội tụ chỉ xác nhận điều kiện dừng bậc nhất.

    Parameters
    ----------
    f : callable, R^n -> R
    x0 : array_like, (n,)
    step : float, bước đầu dương
    mode : str, fixed/decay/backtracking
    momentum : float, [0,1)
    max_iter : int
    tol : float, ngưỡng chuẩn gradient
    gradient : callable hoặc None (Ch3)
    Returns
    -------
    Result
        Nghiệm, lịch sử x/loss/gradient norm và cờ hội tụ.
    Raises
    ------
    ValueError
        Đầu vào, gradient, loss hoặc bước không hợp lệ.
    Complexity
    ----------
    O(max_iter*n) lần gọi f với gradient số; backtracking thêm tối đa 60 lần/vòng.
    """
    x=_vector(x0)
    if mode not in ('fixed','decay','backtracking') or not np.isfinite([step,momentum,tol]).all() or step<=0 or not 0<=momentum<1 or tol<=0 or not isinstance(max_iter,int) or max_iter<0:
        raise ValueError('Tham số GD không hợp lệ')
    v=np.zeros_like(x); path=[]; losses=[]; norms=[]
    for k in range(max_iter+1):
        g=_grad(f,gradient,x); norm=float(np.sqrt(g@g))
        path.append(x.copy()); losses.append(_loss(f,x)); norms.append(norm)
        if norm<=tol or k==max_iter:
            return Result(x,np.array(path),np.array(losses),np.array(norms),norm<=tol,k)
        alpha=step/np.sqrt(k+1) if mode=='decay' else step
        if mode=='backtracking':
            p=momentum*v/step-g
            if g@p>=0: p=-g
            alpha=_armijo(f,x,g,p,step)
            v=alpha*p
        else:
            v=momentum*v-alpha*g
        x=x+v
    raise RuntimeError('unreachable')


def newton(f: Callable,x0: np.ndarray,max_iter: int=100,tol: float=1e-6,
           gradient: Callable | None=None,hessian: Callable | None=None) -> Result:
    """Newton giảm chấn: H p=-g, x<-x+alpha*p (Armijo).

    Parameters
    ----------
    f : callable, R^n -> R
    x0 : array_like, (n,)
    max_iter : int
    tol : float
    gradient, hessian : callable hoặc None (Ch3), (n,), (n,n)
    Returns
    -------
    Result
        Nghiệm và lịch sử, cờ hội tụ theo norm gradient.
    Raises
    ------
    ValueError
        Hessian không PD, shape sai hoặc bước không hợp lệ.
    Complexity
    ----------
    O(max_iter*n³) đại số tuyến tính; O(max_iter*n²) lần gọi f khi sai phân.
    """
    x=_vector(x0)
    if not isinstance(max_iter,int) or max_iter<0 or not np.isfinite(tol) or tol<=0:
        raise ValueError('Tham số Newton không hợp lệ')
    path=[]; losses=[]; norms=[]
    for k in range(max_iter+1):
        g=_grad(f,gradient,x); norm=float(np.sqrt(g@g))
        path.append(x.copy()); losses.append(_loss(f,x)); norms.append(norm)
        if norm<=tol or k==max_iter:
            return Result(x,np.array(path),np.array(losses),np.array(norms),norm<=tol,k)
        H=np.array(numerical_hessian(f,x) if hessian is None else hessian(x.copy()),dtype=float,copy=True)
        if H.shape!=(x.size,x.size): raise ValueError('Hessian sai kích thước')
        p=solve_cholesky(H,-g)
        x=x+_armijo(f,x,g,p,1.)*p
    raise RuntimeError('unreachable')


def equality_quadratic(H: np.ndarray,c: np.ndarray,A: np.ndarray,b: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Min 1/2 x^THx+c^Tx với Ax=b bằng hệ KKT.

    Parameters
    ----------
    H : array_like, (n,n), PD
    c : array_like, (n,)
    A : array_like, (m,n), độc lập hàng
    b : array_like, (m,)
    Returns
    -------
    x, lambda : ndarray, (n,), (m,)
    Raises
    ------
    ValueError
        Shape sai, H không PD hoặc KKT suy biến.
    Complexity
    ----------
    O((n+m)^3) bằng Gauss Ch3.
    """
    c,b=_vector(c),_vector(b)
    H,A=(np.array(z,dtype=float,copy=True) for z in (H,A))
    n,m=c.size,b.size
    if H.shape!=(n,n) or A.shape!=(m,n) or not np.isfinite(A).all():
        raise ValueError('Shape KKT không hợp lệ')
    cholesky(H)
    K=np.block([[H,A.T],[A,np.zeros((m,m))]])
    z=solve_gauss(K,np.concatenate([-c,b]))
    return z[:n],z[n:]
