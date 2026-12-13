"""Demo 5 bài theo spec.md; Oracle độc lập nằm trong tests/."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ch3calc as c
from ch3calc import examples as ex


def main() -> None:
    """In kết quả của các bài đã có; không thay đổi thuật toán."""
    np.set_printoptions(precision=6, suppress=True)
    p = np.array([1., 2., 3.])
    print("\nBAI 1 - Gradient va Hessian")
    print("x =", p, "f =", ex.f1(p))
    print("Gradient giai tich:", ex.grad_f1(p))
    print("Gradient sai phan:", c.numerical_gradient(ex.f1, p))
    print("Hessian giai tich:\n", ex.hess_f1(p))
    print("Hessian sai phan:\n", c.numerical_hessian(ex.f1, p))
    print("Hessian PD:", c.is_positive_definite(ex.hess_f1(p)))

    print("\nBAI 2 - Quy tac chuoi va tich")
    print("Gradient g(f(x)) (n x m):\n",
          c.chain_rule(ex.grad_f2a(p), ex.grad_g2a(ex.f2a(p))))
    q = np.array([1., 2.])
    print("Gradient f(x)^T g(x):", c.product_rule(
        ex.grad_f2b(q), ex.grad_g2b(q), ex.f2b(q), ex.g2b(q)))

    print("\nBAI 3 - Bang 9 dao ham")
    A = np.array([[1., 2.], [3., 4.]])
    X = np.array([[2., 1.], [0., 3.]])
    a, b = np.array([1., 2.]), np.array([3., 4.])
    results = [
        ("a^T x", c.grad_a_dot_x(a, q)),
        ("Ax", c.grad_Ax(A, q)),
        ("x^T A x", c.grad_quadratic_form(A, q)),
        ("||Ax-b||^2", c.grad_sq_residual(A, q, b)),
        ("trace(AX)", c.grad_trace_AX(A, X)),
        ("trace(X^T AX)", c.grad_trace_XtAX(A, X)),
        ("a^T X b", c.grad_aXb(a, X, b)),
        ("||X||_F^2", c.grad_frobenius_sq(X)),
        ("det(X)", c.grad_det(X)),
    ]
    for label, value in results:
        print(label, ":", value)
    print("A =", A, "X =", X, "a =", a, "b =", b, "x =", q)

    print("\nBAI 4 - Ridge")
    X = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])
    y, lam = np.array([2., 3., 5., 7.]), 0.1
    w = c.ridge_solve(X, y, lam)
    print("w* =", w, "loss =", c.ridge_loss(X, y, w, lam))
    print("Gradient tai w*:", c.ridge_grad(X, y, w, lam))
    print("Hessian:\n", c.ridge_hessian(X, lam))

    print("\nBAI 5 - Taylor tai (0,0)")
    center, point = np.zeros(2), np.array([.3, -.4])
    t1 = c.taylor1(ex.f5, ex.grad_f5, center)
    t2 = c.taylor2(ex.f5, ex.grad_f5, ex.hess_f5, center)
    print("x =", point, "f =", ex.f5(point))
    print("T1 =", t1(point), "T2 =", t2(point))
    print("Sai so T1, T2:", abs(ex.f5(point)-t1(point)), abs(ex.f5(point)-t2(point)))


if __name__ == "__main__":
    main()
