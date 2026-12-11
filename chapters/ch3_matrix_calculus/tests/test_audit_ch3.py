"""Oracle bổ sung, viết trước khi sửa mã ngày 10/12/2026.
SymPy tính đạo hàm độc lập; NumPy linalg chỉ dùng tại tests.
"""
import numpy as np
import pytest
import sympy as sp
import ch3calc as c
from ch3calc import examples as ex


@pytest.mark.parametrize('kind', range(9))
@pytest.mark.parametrize('case', ['normal','rectangular','singleton','zero','random'])
def test_table_symbolic(kind, case):
    m,n = {'normal':(2,2),'rectangular':(2,3),'singleton':(1,1),'zero':(2,2),'random':(3,3)}[case]
    rng=np.random.default_rng(2026)
    def arr(shape):
        if case=='zero': return np.zeros(shape)
        if case=='random': return rng.integers(-4,5,size=shape).astype(float)
        return np.arange(1,np.prod(shape)+1,dtype=float).reshape(shape)
    a,b,x=arr((m,)),arr((n,)),arr((n,))
    A,X,Q=arr((m,n)),arr((m,n)),arr((n,n))
    B=arr((m,m)); z=sp.Matrix(sp.symbols(f'z:{n}')); M=sp.Matrix(m,n,sp.symbols(f't:{m*n}'))
    sm=lambda a: sp.Matrix(a.tolist())
    if kind==0: expr=(sm(b).T*z)[0]; got=c.grad_a_dot_x(b,x)
    elif kind==1:
        got=c.grad_Ax(A,x); expected=np.array((sm(A)*z).jacobian(z).T.tolist(),float)
        np.testing.assert_allclose(got,expected); return
    elif kind==2: expr=(z.T*sm(Q)*z)[0]; got=c.grad_quadratic_form(Q,x)
    elif kind==3:
        r=sm(A)*z-sm(a); expr=(r.T*r)[0]; got=c.grad_sq_residual(A,x,a)
    elif kind==4: expr=sp.trace(sm(A.T)*M); got=c.grad_trace_AX(A.T,X)
    elif kind==5: expr=sp.trace(M.T*sm(B)*M); got=c.grad_trace_XtAX(B,X)
    elif kind==6: expr=(sm(a).T*M*sm(b))[0]; got=c.grad_aXb(a,X,b)
    elif kind==7: expr=sum(t*t for t in M); got=c.grad_frobenius_sq(X)
    else:
        M=sp.Matrix(n,n,sp.symbols(f'q:{n*n}')); X=Q; expr=M.det(); got=c.grad_det(X)
        np.testing.assert_allclose(c.cofactor_matrix(X),np.array([float(sp.diff(expr,t).subs(dict(zip(M,X.ravel())))) for t in M]).reshape(X.shape),atol=1e-10)
    vars_=list(z) if kind<4 else list(M)
    vals=x if kind<4 else X.ravel()
    expected=np.array([float(sp.diff(expr,t).subs(dict(zip(vars_,vals)))) for t in vars_]).reshape(got.shape)
    np.testing.assert_allclose(got,expected,atol=1e-10)


@pytest.mark.parametrize('fn', [lambda: c.numerical_gradient(lambda x: np.sum(x*x),[np.nan]),
    lambda: c.numerical_jacobian(lambda x: [[x[0]]],[1.]),
    lambda: c.numerical_jacobian(lambda x: [x[0]] if x[0]>0 else [0.,1.],[0.]),
    lambda: c.numerical_gradient(lambda x: np.array([1.,2.]),[1.]),
    lambda: c.numerical_hessian(lambda x: np.inf,[1.]),
    lambda: c.grad_a_dot_x([np.nan],[1.]),
    lambda: c.grad_frobenius_sq(np.empty((0,2))),
    lambda: c.chain_rule([[np.inf]],[[1.]]),
    lambda: c.product_rule([[1.]],[[1.]],[np.nan],[1.]),
    lambda: c.det_gauss([[np.nan]]),
    lambda: c.solve_gauss([[1.]],[np.inf]),
    lambda: c.ridge_loss([[1.]],[np.nan],[1.],0.),
    lambda: c.ridge_grad([[1.]],[1.],[np.inf],0.),
    lambda: c.ridge_hessian(np.empty((0,2)),0.),
    lambda: c.is_positive_definite(np.empty((0,0))),
    lambda: c.is_positive_definite([[1.]],tol=-1.),
    lambda: c.taylor1(lambda x: 1.,lambda x: [1.,2.],[0.]),
    lambda: c.taylor2(lambda x: 1.,lambda x: [1.],lambda x: [[1.,2.]],[0.]),
    lambda: c.taylor1(lambda x: 1.,lambda x: [1.],[0.])([[1.]]),
    lambda: c.convergence_order([1.,1.],[2.,3.]),
    lambda: c.error_vs_delta(lambda x: x[0]**2,lambda x: [[2.]], [1.],[1e-3]),
    lambda: c.error_vs_delta(lambda x: x[0]**2,lambda x: [2.], [1.],[]),
])
def test_invalid_inputs(fn):
    with pytest.raises(ValueError): fn()


@pytest.mark.parametrize('n',[1,2,4])
@pytest.mark.parametrize('scale',[1.,1e-15])
def test_gauss_scaled_oracle(n,scale):
    rng=np.random.default_rng(3); A=(rng.normal(size=(n,n))+n*np.eye(n))*scale; b=rng.normal(size=n)*scale
    np.testing.assert_allclose(c.solve_gauss(A,b),np.linalg.solve(A,b),rtol=1e-10,atol=1e-10)
    assert np.isclose(c.det_gauss(A),np.linalg.det(A),rtol=1e-10,atol=0)


@pytest.mark.parametrize('seed',[0,2,7])
def test_ridge_independent(seed):
    rng=np.random.default_rng(seed); X=rng.normal(size=(5,3)); y=rng.normal(size=5); w=rng.normal(size=3); lam=.2
    sy=sp.Matrix(y); sx=sp.Matrix(X); z=sp.Matrix(sp.symbols('w:3')); r=sx*z-sy; L=(r.T*r)[0]+lam*(z.T*z)[0]; sub=dict(zip(z,w))
    np.testing.assert_allclose(c.ridge_grad(X,y,w,lam),[float(sp.diff(L,t).subs(sub)) for t in z],atol=1e-10)
    np.testing.assert_allclose(c.ridge_hessian(X,lam),np.array(sp.hessian(L,z),float),atol=1e-10)
    assert c.ridge_loss(X,y,w,lam)==pytest.approx(float(L.subs(sub)))
    np.testing.assert_allclose(c.ridge_solve(X,y,lam),np.linalg.solve(X.T@X+lam*np.eye(3),X.T@y),atol=1e-10)


def test_slope_exact():
    r=np.array([.1,.2,.4,.8]); assert c.convergence_order(r,3*r**2.5)==pytest.approx(2.5)


@pytest.mark.parametrize('order',[1,2])
def test_taylor_no_broadcast(order):
    f=lambda x: float(x@x); grad=lambda x: 2*x; hess=lambda x: 2*np.eye(2)
    t=c.taylor1(f,grad,[0.,0.]) if order==1 else c.taylor2(f,grad,hess,[0.,0.])
    with pytest.raises(ValueError): t([1.])


@pytest.mark.parametrize('n',[1,2,3])
def test_pd_scale_invariance(n):
    H=np.eye(n)*1e-15
    assert np.all(np.linalg.eigvalsh(H)>0)
    assert c.is_positive_definite(H)


def test_zero_matrix_det_and_solve():
    assert c.det_gauss([[0.]])==0.
    with pytest.raises(ValueError): c.solve_gauss([[0.]],[1.])


@pytest.mark.parametrize('point',[[1.,2.,3.],[-2.,3.,0.],[0.,0.,0.],[1.,0.,-1.],np.random.default_rng(12).normal(size=3)])
def test_examples_symbolic(point):
    x,y,z=sp.symbols('x y z'); p=np.asarray(point); sub=dict(zip((x,y,z),p))
    f=x*x+2*x*y+3*y*y-y*z+z*z
    assert ex.f1(p)==pytest.approx(float(f.subs(sub)))
    np.testing.assert_allclose(ex.grad_f1(p),[float(sp.diff(f,t).subs(sub)) for t in (x,y,z)])
    np.testing.assert_allclose(ex.hess_f1(p),np.array(sp.hessian(f,(x,y,z)),float))
    for func,deriv,expr,variables,pt in [
        (ex.f2a,ex.grad_f2a,sp.Matrix([x*y,y+z,z]),(x,y,z),p),
        (ex.g2a,ex.grad_g2a,sp.Matrix([x+z,y*z]),(x,y,z),p),
        (ex.f2b,ex.grad_f2b,sp.Matrix([x*x,x*y]),(x,y),p[:2]),
        (ex.g2b,ex.grad_g2b,sp.Matrix([y,x+y]),(x,y),p[:2]),
    ]:
        sub2=dict(zip(variables,pt))
        np.testing.assert_allclose(func(pt),np.array(expr.subs(sub2),float).ravel())
        np.testing.assert_allclose(deriv(pt),np.array(expr.jacobian(variables).T.subs(sub2),float))
    f5=sp.exp(x)*sp.cos(y); sub5=dict(zip((x,y),p[:2]))
    assert ex.f5(p[:2])==pytest.approx(float(f5.subs(sub5)))
    np.testing.assert_allclose(ex.grad_f5(p[:2]),[float(sp.diff(f5,t).subs(sub5)) for t in (x,y)],atol=1e-12)
    np.testing.assert_allclose(ex.hess_f5(p[:2]),np.array(sp.hessian(f5,(x,y)).subs(sub5),float),atol=1e-12)


def test_small_nonsymmetric_is_not_pd():
    H=np.array([[2.,1.],[0.,2.]])*1e-15
    assert not c.is_positive_definite(H)
