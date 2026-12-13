"""Portable QP tests with independent analytic and geometric oracles."""
import numpy as np
import pytest
from chapters.ch5_optimization.src import models
from chapters.ch5_optimization.mathml import polygon_to_halfspaces, closest_point_on_convex_polygon

G=np.array([[1,0],[-1,0],[0,1],[0,-1.]])
h=np.array([2,0,2,0.])

@pytest.mark.parametrize('a',[[3,1],[1,1],[-1,4],[2,2],[-3,-5]])
def test_scipy_box(a):
    x,backend=models.closest_polyhedron(a,G,h,backend='scipy')
    assert backend=='scipy'
    np.testing.assert_allclose(x,np.clip(a,0,2),atol=1e-7)
    assert np.all(G@x<=h+1e-7)

def test_scipy_polygon():
    v=np.array([[1,1],[5,1],[6,4],[3,5],[1,3]])
    a=np.array([7.,6.]); g,b=polygon_to_halfspaces(v)
    expected,_=closest_point_on_convex_polygon(a,v)
    x,backend=models.closest_polyhedron(a,g,b,backend='scipy')
    assert backend=='scipy'
    np.testing.assert_allclose(x,expected,atol=1e-7)

def test_unbounded_feasible_region():
    x,_=models.closest_polyhedron([-4,3],[[-1,0]],[0],backend='scipy')
    np.testing.assert_allclose(x,[0,3],atol=1e-7)

def test_infeasible_region():
    with pytest.raises(ValueError):
        models.closest_polyhedron([0],[[1],[-1]],[0,-1],backend='scipy')

def test_auto_fallback_and_strict(monkeypatch):
    def unavailable(*args):
        raise models.CVXOPTUnavailable('simulated missing backend')
    monkeypatch.setattr(models,'closest_polyhedron_cvxopt',unavailable)
    x,backend=models.closest_polyhedron([3,1],G,h)
    assert backend=='scipy'
    np.testing.assert_allclose(x,[2,1],atol=1e-7)
    with pytest.raises(models.CVXOPTUnavailable):
        models.closest_polyhedron([3,1],G,h,backend='cvxopt')

def test_no_fallback_on_solver_failure(monkeypatch):
    def failure(*args):
        raise ValueError('solver failed')
    monkeypatch.setattr(models,'closest_polyhedron_cvxopt',failure)
    with pytest.raises(ValueError,match='solver failed'):
        models.closest_polyhedron([3,1],G,h)

def test_real_auto():
    x,backend=models.closest_polyhedron([3,1],G,h)
    assert backend in ('cvxopt','scipy')
    np.testing.assert_allclose(x,[2,1],atol=1e-6)

def test_invalid():
    with pytest.raises(ValueError): models.closest_polyhedron([1],G,h)
    with pytest.raises(ValueError): models.closest_polyhedron([1,1],G,h,backend='bad')
