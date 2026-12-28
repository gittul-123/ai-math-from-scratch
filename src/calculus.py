import os

import matplotlib.pyplot as plt
import numpy as np

def f(x):
    """f(x) = x^2"""
    return x ** 2


def numerical_derivative(func, x, h=1e-5):
    """중심차분법: (func(x+h) - func(x-h)) / (2h)"""
    return (func(x+h) - func(x-h)) / (2 * h)

def g(x, y):
    """f(x, y) = x^2 + y^2"""
    return x ** 2 + y ** 2


def numerical_gradient(func, x, y, h=1e-5):
    """중심차분법으로 (df/dx, df/dy)를 구한다."""
    dx = (func(x + h, y) - func(x - h, y)) / (2 * h)
    dy = (func(x, y + h) - func(x, y - h)) / (2 * h)
    return dx, dy


def plot_gradient():
    """등고선 위에 Gradient 화살표를 그려 저장한다."""
    line = np.linspace(-3, 3, 100)
    X, Y = np.meshgrid(line, line)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, g(X, Y), levels=10)

    points = np.linspace(-2, 2, 5)
    px, py = np.meshgrid(points, points)
    dx, dy = numerical_gradient(g, px, py)
    plt.quiver(px, py, dx, dy)

    plt.axis("equal")
    plt.title("gradient of x^2 + y^2")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/gradient.png")
    plt.show()

if __name__ == "__main__":
    value = numerical_derivative(f, 3)
    error = abs(value - 6)
    print(f"수치 미분={value:.6f}, 해석적 미분=6, 오차={error:.2e}")
    plot_gradient()