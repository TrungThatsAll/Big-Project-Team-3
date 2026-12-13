"""Đối chiếu độc lập theo từng nhóm hàm, 2 ca thường + 2 biên + 1 seed.

Không lấy kết quả từ chính hàm đang kiểm. Các oracle SymPy/NumPy chỉ ở tests.
Các hàm bảng đạo hàm và ví dụ đã có 5 ca độc lập ở test_audit_ch3.py;
ở đây tập trung bổ sung các API còn lại và helper.
"""
import math
import numpy as np
import pytest
import sympy as sp
import ch3calc as c
from ch3calc import numerical, derivative_table as table, chain_product as chain
from ch3calc import _validation as validation, _linalg as linalg, examples, ridge, taylor, analysis_tools

CASES = ['normal1','normal2','singleton','zero','seeded']


def point(case):
    return np.array({'normal1':[1.,2.], 'normal2':[-2.,.5,3.], 'singleton':[2.], 'zero':[0.,0.],
                     'seeded':np.random.default_rng(31).normal(size=4)}[case], dtype=float)


@pytest.mark.parametrize('case', CASES)
def test_bai1_independent_numerical(case):
    x = point(case); n = x.size
    a = np.arange(1., n+1); b = np.arange(n, 0., -1.)
    f = lambda p: sum(a[i]*p[i]**2+b[i]*p[i] for i in range(n))
    expected = 2*a*x+b
    np.testing.assert_allclose(c.numerical_gradient(f, x), expected, atol=1e-8, rtol=1e-7)
    d = 1e-5
    np.testing.assert_allclose(c.numerical_gradient(f, x, d, 'forward'), expected+a*d, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(c.numerical_hessian(f, x), np.diag(2*a), atol=5e-6, rtol=1e-7)
    # Vector đầu ra có hai thành phần: sum(a*x), sum(b*x^2).
    g = lambda p: [sum(a*p), sum(b*p*p)]
    np.testing.assert_allclose(c.numerical_jacobian(g, x), np.column_stack((a,2*b*x)), atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize('case', CASES)
def test_bai2_independent_chain_and_product(case):
    p = point(case); n = p.size
    v = sp.Matrix(sp.symbols(f'x:{n}'))
    k = 1 if case=='singleton' else 2
    a = np.arange(1.,n*k+1).reshape(k,n)
    b = np.arange(1.,k+1.)
    if case == 'seeded': a = np.random.default_rng(17).integers(-3,4,size=(k,n))
    if case == 'zero': a = np.zeros_like(a)
    f = sp.Matrix(a.tolist())*v
    g = sp.Matrix([b[i]*f[i]**2 for i in range(k)])
    sub = dict(zip(v,p)); fval = np.array(f.subs(sub),float).ravel()
    # Đạo hàm trực tiếp của hợp thành, không nhân hai gradient để tạo oracle.
    expected_chain = np.array(g.jacobian(v).T.subs(sub),float)
    np.testing.assert_allclose(c.chain_rule(a.T,np.diag(2*b*fval)), expected_chain, atol=1e-10, rtol=1e-10)
    gval=np.array(g.subs(sub),float).ravel(); gg=np.array(g.jacobian(v).T.subs(sub),float)
    expected_prod=np.array([float(sp.diff((f.T*g)[0],t).subs(sub)) for t in v])
    np.testing.assert_allclose(c.product_rule(a.T,gg,fval,gval),expected_prod,atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize('case', CASES)
def test_bai3_independent_error_curve(case):
    x=point(case); a=np.arange(1.,x.size+1); b=np.arange(x.size,0.,-1.)
    f=lambda p: float(sum(a*p*p+b*p)); grad=lambda p: 2*a*p+b
    d=np.array([.5,.25,.125]); denom=math.hypot(*grad(x))
    # Với hàm bậc hai, forward sai đúng delta*a; central không có sai số cắt cụt.
    expected=d*math.hypot(*a)/denom
    np.testing.assert_allclose(c.error_vs_delta(f,grad,x,d,'forward'),expected,atol=1e-12,rtol=1e-10)
    np.testing.assert_allclose(c.error_vs_delta(f,grad,x,d,'central'),np.zeros_like(d),atol=1e-12)


@pytest.mark.parametrize('case', CASES)
def test_bai4_independent_ridge(case):
    w=point(case); n=w.size
    X=np.vstack([np.eye(n), np.arange(1.,n+1)])
    y=np.arange(1.,X.shape[0]+1); lam=.3
    if case=='singleton': X=np.array([[2.]]); y=np.array([3.])
    if case=='zero': lam=0.  # full rank, nên nghiệm duy nhất
    if case=='seeded':
        rng=np.random.default_rng(43); X=rng.normal(size=(n+2,n)); y=rng.normal(size=n+2)
    v=sp.Matrix(sp.symbols(f'w:{n}'))
    residual=sp.Matrix(X.tolist())*v-sp.Matrix(y.tolist())
    loss=(residual.T*residual)[0]+lam*(v.T*v)[0]; sub=dict(zip(v,w))
    assert c.ridge_loss(X,y,w,lam)==pytest.approx(float(loss.subs(sub)),abs=1e-10)
    np.testing.assert_allclose(c.ridge_grad(X,y,w,lam),[float(sp.diff(loss,t).subs(sub)) for t in v],atol=1e-10)
    H=np.array(sp.hessian(loss,v),float)
    np.testing.assert_allclose(c.ridge_hessian(X,lam),H,atol=1e-10)
    # Oracle nghiệm dùng least-squares mở rộng (không khử Gauss phương trình chuẩn).
    X_aug=np.vstack([X,np.sqrt(lam)*np.eye(n)]); y_aug=np.concatenate([y,np.zeros(n)])
    expected=np.linalg.lstsq(X_aug,y_aug,rcond=None)[0]
    np.testing.assert_allclose(c.ridge_solve(X,y,lam),expected,atol=1e-9,rtol=1e-9)
    assert c.is_positive_definite(H)==bool(np.all(np.linalg.eigvalsh(H)>0))


@pytest.mark.parametrize('A,b', [([[2.,1.],[1.,3.]],[2.,-1.]), ([[0.,2.],[3.,1.]],[4.,5.]),
    ([[2.]],[6.]), ([[0.,0.],[0.,0.]],[0.,0.]),
    (np.random.default_rng(11).normal(size=(3,3))+3*np.eye(3),[1.,2.,3.])], ids=CASES)
def test_bai4_independent_gauss(A,b):
    A=np.asarray(A,float); b=np.asarray(b,float)
    expected=float(np.linalg.det(A)); assert c.det_gauss(A)==pytest.approx(expected,abs=1e-10)
    if expected==0:
        with pytest.raises(ValueError): c.solve_gauss(A,b)
    else:
        np.testing.assert_allclose(c.solve_gauss(A,b),np.linalg.solve(A,b),atol=1e-10)


@pytest.mark.parametrize('H', [np.diag([1.,3.]),np.array([[3.,1.],[1.,2.]]),np.array([[2.]]),
    np.diag([0.,1.]), (lambda A:A.T@A+np.eye(3))(np.random.default_rng(22).normal(size=(3,3)))], ids=CASES)
def test_bai4_independent_pd(H):
    assert c.is_positive_definite(H)==bool(np.all(np.linalg.eigvalsh(H)>0))


@pytest.mark.parametrize('case', CASES)
def test_bai5_independent_taylor(case):
    p=point(case); n=p.size; center=np.arange(n,dtype=float)*.1
    a=np.arange(1.,n+1); b=np.arange(n,0.,-1.)
    f=lambda x: float(sum(a*x*x+b*x)+2.)
    grad=lambda x: 2*a*x+b; hess=lambda x: np.diag(2*a)
    # Bậc 2 chính xác với đa thức bậc 2; bậc 1 thiếu sum a_i*h_i^2.
    full=float(sum(a*p*p+b*p)+2.)
    t1_expected=full-sum(a*(p-center)**2)
    assert c.taylor1(f,grad,center)(p)==pytest.approx(t1_expected,abs=1e-10)
    assert c.taylor2(f,grad,hess,center)(p)==pytest.approx(full,abs=1e-10)
    if case=='zero':
        assert c.taylor1(f,grad,center)(center)==pytest.approx(f(center))
        assert c.taylor2(f,grad,hess,center)(center)==pytest.approx(f(center))


@pytest.mark.parametrize('r,p', [([.1,.2,.4],2.),([.5,1.,2.],3.),([1.,2.],0.),([.1,.2,.4],-1.),
    (np.random.default_rng(25).uniform(.1,1.,5),2.5)], ids=['normal1','normal2','two_points','constant_errors','seeded'])
def test_bai5_independent_convergence_order(r,p):
    r=np.asarray(r); errors=3*r**p
    assert c.convergence_order(r,errors)==pytest.approx(p,abs=1e-12)


@pytest.mark.parametrize('case', CASES)
def test_validation_helpers(case):
    x=point(case)
    expected=np.array(x,dtype=np.float64)
    np.testing.assert_array_equal(validation.finite_array(x,'x'),expected)
    assert validation.finite_array(x,'x').dtype==np.float64
    assert validation.scalar_value(x[0])==float(x[0])
    assert numerical._check_delta(abs(float(x[0]))+1.)==abs(float(x[0]))+1.
    np.testing.assert_array_equal(numerical._check_point(x),expected)
    np.testing.assert_array_equal(table._vec(x,'x'),expected)
    np.testing.assert_array_equal(taylor._center(x),expected)
    np.testing.assert_array_equal(examples._point(x,x.size),expected)
    A=np.diag(x)
    np.testing.assert_array_equal(linalg._as_square(A),A)
    np.testing.assert_array_equal(chain._mat(A,'A'),A)
    np.testing.assert_array_equal(table._mat(A,'A'),A)
    X,y,w,lam=ridge._check(A,x,.1,x)
    np.testing.assert_array_equal(X,A); np.testing.assert_array_equal(y,x); np.testing.assert_array_equal(w,x)
    assert lam==.1
    assert analysis_tools._norm2(x)==pytest.approx(math.hypot(*x),abs=1e-14)
    # Hai helper trả bản sao cần tách khỏi dữ liệu người gọi.
    assert not np.shares_memory(numerical._check_point(x),x)
    assert not np.shares_memory(taylor._center(x),x)
    assert not np.shares_memory(linalg._as_square(A),A)


@pytest.mark.parametrize('bad',[np.nan,np.inf])
def test_validation_helpers_reject_nonfinite(bad):
    for fn in [lambda: validation.finite_array([bad],'x'),lambda:validation.scalar_value(bad),
        lambda:numerical._check_delta(bad),lambda:numerical._check_point([bad]),
        lambda:table._vec([bad],'x'),lambda:table._mat([[bad]],'x'),lambda:chain._mat([[bad]],'x'),
        lambda:linalg._as_square([[bad]]),lambda:taylor._center([bad]),lambda:examples._point([bad],1),
        lambda:ridge._check([[bad]],[1.],.1),lambda:analysis_tools._norm2([bad])]:
        with pytest.raises(ValueError): fn()
