"""Ví dụ bài giảng và hai bài tự đặt, dùng thuật toán của Chapter 1."""
import numpy as np
from src import ch1


def main() -> None:
    a = np.array([[1., 2.], [3., 4.]])
    b = np.array([[2., 0.], [1., 2.]])
    print('1. Phép toán: tổng, tích, chuyển vị, lũy thừa:')
    for value in (ch1.add(a, b), ch1.multiply(a, b),
                  ch1.transpose(a), ch1.matrix_power(a, 2)):
        print(value)
    print('2. Đề mẫu: det=2, nghịch đảo ma trận 3x3:')
    c = np.array([[1., 2., -1.], [1., 2., 1.], [2., 3., 0.]])
    print(ch1.determinant_laplace(c), ch1.determinant_gauss(c))
    print(ch1.inverse_gauss_jordan(c), ch1.inverse_adjugate(c), sep='\n')
    print('3. Hạng ma trận 3x5 (kỳ vọng 2):')
    d = [[1, 2, 1, 3, 4], [2, 4, 0, 2, 2], [3, 6, 1, 5, 6]]
    print(ch1.rank_gauss(d))
    print('4. Tham số m: det=2(m-2), khả nghịch khi m != 2:')
    for m in (1., 2., 3.):
        print(m, ch1.determinant_gauss([[m, 1, 0], [2, 1, 1], [0, 0, 2]]))
    print('5. (X-A) A^T = B, A^k đường chéo:')
    x = ch1.add(a, ch1.multiply(b, ch1.inverse_gauss_jordan(ch1.transpose(a))))
    print(x, ch1.multiply(x-a, ch1.transpose(a)), sep='\n')
    print(ch1.matrix_power(np.diag([2., -3.]), 4))
    print('6. Bài tự đặt cơ bản 4x4: det=6(m-3), m != 3:')
    for m in (2., 3., 4.):
        mat = [[m, 1, 0, 0], [3, 1, 1, 0], [0, 0, 2, 1], [0, 0, 0, 3]]
        print(m, ch1.determinant_gauss(mat), ch1.rank_gauss(mat))
    print('7. Bài tự đặt ML: x=[0,1,2,3], y=[1,3,4,6]:')
    w, pred, mse = ch1.linear_regression_normal_equation([0, 1, 2, 3], [1, 3, 4, 6])
    print('w=', w, 'prediction=', pred, 'MSE=', mse)


if __name__ == '__main__':
    main()
