import os
import numpy as np
import pytest
from scipy.optimize import minimize
from chapters.ch5_optimization.src.convexity import sampled_jensen, hessian_convexity
from chapters.ch5_optimization.src.optimizers import gradient_descent, newton, equality_quadratic
from chapters.ch5_optimization.src.models import transportation_standard_form, basic_lp, regression_loss, closest_polyhedron_cvxopt

FUNCS = [
    (lambda x: float(x @ x), True),
    (lambda x: float(x[0]**2), True),
    (lambda x: float(2*x[0]-x[1]), True),
    (lambda x: float(np.sum(x**4)), True),
    (lambda x: float(-x @ x), False),
    (lambda x: float(x[0]**2-x[1]**2), False),
]
@pytest.mark.parametrize('f,expected', FUNCS)
def test_six_convexity(f, expected):
    assert sampled_jensen(f, [-2,-2], [2,2], seed=42) is expected
    assert hessian_convexity(f, [[-1,1],[0,0],[1,-1]])[0] is expected

@pytest.mark.parametrize('low,high', [([1],[0]), ([],[])])
def test_invalid_jensen(low, high):
    with pytest.raises(ValueError): sampled_jensen(lambda x: 0, low, high)

@pytest.mark.parametrize('mode',['fixed','decay','backtracking'])
@pytest.mark.parametrize('momentum',[0.,0.3])
def test_gd_quadratic(mode,momentum):
    f=lambda x: float((x[0]-2)**2+2*(x[1]+1)**2)
    x0=np.array([4.,3.]); copy=x0.copy()
    out=gradient_descent(f,x0,step=.2,mode=mode,momentum=momentum,max_iter=4000,tol=1e-6)
    assert out.converged and np.allclose(out.x,[2,-1],atol=2e-6)
    assert np.array_equal(x0,copy) and out.losses[-1]<1e-10
    assert np.allclose(out.x,minimize(f,x0).x,atol=2e-6)

def test_nonconvergence_and_initial_optimum():
    f=lambda x: float(x@x)
    out=gradient_descent(f,[1.],step=2,max_iter=5)
    assert not out.converged and out.losses[-1]>out.losses[0]
    out=gradient_descent(f,[0.])
    assert out.converged and out.iterations==0

@pytest.mark.parametrize('kw',[{'step':0},{'momentum':1},{'mode':'bad'},{'max_iter':-1}])
def test_gd_invalid(kw):
    with pytest.raises(ValueError): gradient_descent(lambda x:float(x@x),[1.],**kw)

def test_newton_quadratic():
    f=lambda x:float(2*(x[0]-3)**2+(x[1]+1)**2)
    out=newton(f,[0.,0.])
    assert out.converged and np.allclose(out.x,[3,-1],atol=1e-6)
    assert out.iterations<=3 and np.all(np.diff(out.losses)<=1e-10)

def test_newton_indefinite():
    with pytest.raises(ValueError): newton(lambda x:float(-x@x),[1.])

def test_newton_invalid_hessian():
    with pytest.raises(ValueError): newton(lambda x:float(x@x),[1.,2.],hessian=lambda x:np.eye(3))

def test_lagrange_oracle():
    x,lam=equality_quadratic(2*np.eye(2),[0,0],[[1,1]],[1])
    assert np.allclose(x,[.5,.5]) and np.allclose(lam,[-1])
    assert np.allclose(2*x+lam,0)

@pytest.mark.parametrize('A,b',[([[1,1],[2,2]],[1,2]), ([[1,1]],[1,2])])
def test_lagrange_invalid(A,b):
    with pytest.raises(ValueError): equality_quadratic(2*np.eye(2),[0,0],A,b)

def test_transport_standard():
    c,A,b,shape=transportation_standard_form([1000,800],[800,600],[[50,80],[100,40]])
    x=np.array([800,0,200,0,600,200])
    assert shape==(2,3) and np.allclose(A@x,b) and np.isclose(c@x,64000)
    c,A,b,shape=transportation_standard_form([3],[3],[[2]])
    assert shape==(1,1) and np.allclose(A@[3],b) and c@[3]==6

def test_basic_lp():
    x,value=basic_lp()
    assert np.allclose(x,[2,2]) and np.isclose(value,10)

def test_regression():
    X=np.column_stack([np.arange(-2,3),np.ones(5)])
    y=2*X[:,0]+1
    f=regression_loss(X,y)
    out=gradient_descent(f,[0.,0.],step=.3,tol=1e-7)
    oracle=np.linalg.lstsq(X,y,rcond=None)[0]
    assert out.converged and np.allclose(out.x,oracle,atol=1e-6) and f(out.x)<1e-12

def require_cvxopt():
    if os.environ.get('CH5_REQUIRE_CVXOPT') == '1':
        import cvxopt  # Missing or broken native backend must fail acceptance.
    else:
        try:
            from cvxopt import matrix, solvers
        except (ImportError, OSError) as exc:
            pytest.skip(f'Native CVXOPT unavailable: {exc}')


@pytest.mark.parametrize('a,expected', [([3,1],[2,1]), ([1,1],[1,1]), ([-1,4],[0,2])])
def test_cvxopt_box(a, expected):
    require_cvxopt()
    G=np.array([[1,0],[-1,0],[0,1],[0,-1.]])
    h=np.array([2,0,2,0])
    x=closest_polyhedron_cvxopt(a,G,h)
    assert np.allclose(x,expected,atol=1e-6)
    assert np.all(G@x<=h+1e-7)


def test_cvxopt_polygon_oracle():
    require_cvxopt()
    from chapters.ch5_optimization.mathml import polygon_to_halfspaces, closest_point_on_convex_polygon
    v=np.array([[1,1],[5,1],[6,4],[3,5],[1,3]])
    a=np.array([7.,6.])
    G,h=polygon_to_halfspaces(v)
    x=closest_polyhedron_cvxopt(a,G,h)
    oracle,_=closest_point_on_convex_polygon(a,v)
    assert np.allclose(x,oracle,atol=1e-5)
    assert np.all(G@x<=h+1e-7)
    assert np.allclose(x,[6,4],atol=1e-5)

@pytest.mark.parametrize('s,d,c',[([1],[2],[[1]]),([1],[1],[[float('nan')]])])
def test_transport_standard_invalid(s,d,c):
    with pytest.raises(ValueError): transportation_standard_form(s,d,c)


def test_regression_loss_manual_and_immutable():
    X=np.array([[1.,1.],[2.,1.]])
    y=np.array([3.,5.])
    f=regression_loss(X,y)
    assert f([0,0])==8.5 and f([2,1])==0
    X[:]=100; y[:]=0
    assert f([2,1])==0
    with pytest.raises(ValueError): f([1])
    with pytest.raises(ValueError): regression_loss([[1,2]],[1,2])


def test_hessian_convexity_edges():
    f=lambda x:float(2*x[0]**2)
    flag,eigs=hessian_convexity(f,[[1],[2]])
    assert flag and np.allclose(eigs,4,atol=1e-6)
    with pytest.raises(ValueError): hessian_convexity(f,[])
    with pytest.raises(ValueError): hessian_convexity(f,[[float('nan')]])


def test_qp_invalid_inputs_without_backend():
    with pytest.raises(ValueError): closest_polyhedron_cvxopt([1,2],[[1]],[0])
    with pytest.raises(ValueError): closest_polyhedron_cvxopt([1,2],[[1,0]],[float('nan')])


def test_open_transport_shortage_slide_oracle():
    # Slide: S<R, dummy source supplies missing amount at zero cost.
    from scipy.optimize import linprog
    c,A,b,shape=transportation_standard_form([3],[2,3],[[1,4]],allow_shortage=True)
    expected=np.array([2.,1.,0.,2.])
    assert shape==(2,2) and np.allclose(A@expected,b) and c@expected==6
    res=linprog(c,A_eq=A,b_eq=b,bounds=(0,None),method='highs')
    assert res.success and np.allclose(res.x,expected) and res.fun==6


def test_open_transport_shortage_zero_supply():
    c,A,b,shape=transportation_standard_form([0],[2],[[7]],allow_shortage=True)
    assert shape==(2,1) and np.allclose(A@[0,2],b) and c@[0,2]==0
