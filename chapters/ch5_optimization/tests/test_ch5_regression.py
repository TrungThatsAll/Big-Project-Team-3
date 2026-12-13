import numpy as np
import pytest
from chapters.ch5_optimization.mathml import (check_quadratic_convexity, solve_cutting_stock_milp,
                            polygon_to_halfspaces, closest_point_on_convex_polygon,
                            solve_transportation_lp, verify_halfspace_convexity)

@pytest.mark.parametrize('H,expected',[(np.diag([2.,0]),True),(np.zeros((2,2)),True),(np.diag([0.,-1]),False),(np.array([[1.,2.],[2.,1.]]),False)])
def test_psd_oracle(H,expected):
    result,_=check_quadratic_convexity(H)
    assert result is expected and result==bool(np.min(np.linalg.eigvalsh(H))>=-1e-10)

def test_odd_exact_cut():
    P,k,w=solve_cutting_stock_milp(10,[4],[7])
    assert np.allclose(P.T@k,[7]) and k.sum()==4 and w==12

def test_empty_demand():
    P,k,w=solve_cutting_stock_milp(10,[4,3],[0,0])
    assert np.allclose(P.T@k,[0,0]) and k.sum()==0 and w==0

@pytest.mark.parametrize('lengths,demands',[([4],[1.5]),([4,3],[1]),([],[]),([np.nan],[2])])
def test_cut_invalid(lengths,demands):
    with pytest.raises(ValueError): solve_cutting_stock_milp(10,lengths,demands)

def test_star_rejected():
    theta=np.arange(5)*2*np.pi/5
    points=np.column_stack([np.cos(theta),np.sin(theta)])[[0,2,4,1,3]]
    with pytest.raises(ValueError,match='lồi'): polygon_to_halfspaces(points)

@pytest.mark.parametrize('vertices',[[[0,0],[1,0],[1,0],[0,1]],[[0,0],[1,0],[2,0]]])
def test_polygon_degenerate(vertices):
    with pytest.raises(ValueError): polygon_to_halfspaces(vertices)

def test_clockwise_projection():
    vertices=np.array([[0,0],[0,2],[2,2],[2,0]])
    G,h=polygon_to_halfspaces(vertices)
    assert np.all(G@vertices.T<=h[:,None]+1e-9)
    p,dist=closest_point_on_convex_polygon([3,1],vertices)
    assert np.allclose(p,[2,1]) and dist==1

@pytest.mark.parametrize('s,d,c',[([np.nan],[1],[[1]]),([],[],np.zeros((0,0))),([1],[1],[[-1]])])
def test_transport_invalid(s,d,c):
    with pytest.raises(ValueError): solve_transportation_lp(s,d,c)

def test_halfspace_nan():
    with pytest.raises(ValueError): verify_halfspace_convexity([1],3,[np.nan],[2],.5)


def test_cut_random_independent_integer_oracle():
    from scipy.optimize import milp, LinearConstraint, Bounds
    rng=np.random.default_rng(2026)
    # All nonempty patterns for stock 7 and lengths 2,3, computed independently.
    P=np.array([[0,1],[0,2],[1,0],[1,1],[2,0],[2,1],[3,0]])
    for d in rng.integers(1,8,size=(8,2)):
        res=milp(np.ones(len(P)),integrality=np.ones(len(P)),bounds=Bounds(0,np.inf),constraints=LinearConstraint(P.T,d,d))
        assert res.success
        patterns,counts,waste=solve_cutting_stock_milp(7,[2,3],d)
        assert np.allclose(patterns.T@counts,d)
        assert np.isclose(counts.sum(),res.fun,atol=1e-8)
        assert np.isclose(waste,7*res.fun-np.dot(d,[2,3]))


def test_root_compatibility_without_pilot():
    # pytest prepend mode may put chapters/ ahead of repo root. A fresh Python
    # process verifies the documented root import without cached module names.
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    code = """
import numpy as np
import mathml
from chapters.ch5_optimization import mathml as legacy
assert mathml.check_quadratic_convexity is legacy.check_quadratic_convexity
assert mathml.check_quadratic_convexity(np.diag([2., 0.]))[0]
assert "flow.pivot.src.mathml_pivot" not in __import__("sys").modules
out = mathml.gradient_descent(lambda x: float((x[0]-2)**2), [0.], step=.25)
assert out.converged and np.allclose(out.x, [2.], atol=1e-6)
"""
    subprocess.run([sys.executable, '-c', code], cwd=root, check=True)
