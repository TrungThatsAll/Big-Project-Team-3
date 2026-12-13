"""Compatibility facade for shared optimization and probability APIs."""
from chapters.ch5_optimization.mathml import (
    solve_transportation_lp, verify_halfspace_convexity, check_quadratic_convexity,
    solve_cutting_stock_milp, polygon_to_halfspaces, closest_point_on_convex_polygon,
)
from chapters.ch5_optimization.src.optimizers import gradient_descent, newton, equality_quadratic, Result
from chapters.ch5_optimization.src.convexity import sampled_jensen, hessian_convexity
from chapters.ch5_optimization.src.models import (transportation_standard_form, basic_lp, regression_loss, closest_polyhedron, closest_polyhedron_cvxopt, CVXOPTUnavailable)

# Resolve probability names lazily, so importing Ch5 does not load Ch4.
def __getattr__(name):
    if name.startswith('_'):
        raise AttributeError(name)
    from chapters.ch4_probability.src import mathml as probability
    if name in probability.__dict__ and not name.startswith('_'):
        return probability.__dict__[name]
    raise AttributeError(name)
