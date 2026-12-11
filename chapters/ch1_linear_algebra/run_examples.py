"""Chạy 4 bài minh họa đã chốt Oracle trong spec.md."""
import numpy as np
from src.ch1 import add, multiply, transpose, matrix_power, determinant_laplace, determinant_gauss, inverse_gauss_jordan, rank_gauss, linear_regression_normal_equation

A = np.array([[1., 2.], [3., 4.]])
B = np.array([[2., 0.], [1., 2.]])
print("Bài 1 – A+B:\n", add(A, B), "\nAB:\n", multiply(A, B), "\nA.T:\n", transpose(A), "\nA^2:\n", matrix_power(A, 2))

C = np.array([[2., 1., 0.], [1., 2., 1.], [0., 1., 2.]])
print("\nBài 2 – det Laplace:", determinant_laplace(C), "det Gauss:", determinant_gauss(C), "\nA^-1:\n", inverse_gauss_jordan(C))

D = np.array([[1., 2., 1., 3.], [2., 4., 0., 2.], [3., 6., 1., 5.]])
print("\nBài 3 – rank:", rank_gauss(D))

w, y_hat, mse = linear_regression_normal_equation([0, 1, 2], [1, 3, 5])
print("\nBài 4 – w:", w, "prediction:", y_hat, "MSE:", mse)
