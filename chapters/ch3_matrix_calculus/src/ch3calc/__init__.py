"""ch3calc – Chương 3: Giải tích ma trận (tự cài bằng NumPy cơ bản)."""
from ._linalg import det_gauss, solve_gauss
from .analysis_tools import error_vs_delta
from .chain_product import chain_rule, product_rule
from .derivative_table import (cofactor_matrix, grad_Ax, grad_a_dot_x, grad_aXb, grad_det, grad_frobenius_sq,
                               grad_quadratic_form, grad_sq_residual, grad_trace_AX, grad_trace_XtAX)
from .numerical import numerical_gradient, numerical_hessian, numerical_jacobian
from .ridge import is_positive_definite, ridge_grad, ridge_hessian, ridge_loss, ridge_solve
from .taylor import convergence_order, taylor1, taylor2

__all__ = [
    "det_gauss", "solve_gauss", "error_vs_delta", "chain_rule", "product_rule", "cofactor_matrix",
    "grad_Ax", "grad_a_dot_x", "grad_aXb", "grad_det", "grad_frobenius_sq", "grad_quadratic_form",
    "grad_sq_residual", "grad_trace_AX", "grad_trace_XtAX", "numerical_gradient", "numerical_hessian",
    "numerical_jacobian", "is_positive_definite", "ridge_grad", "ridge_hessian", "ridge_loss", "ridge_solve",
    "convergence_order", "taylor1", "taylor2",
]
