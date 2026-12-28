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
    """등고선 위의 점들에 Gradient 화살표를 그려 저장한다."""
    line = np.linspace(-3.3, 3.3, 200)
    X, Y = np.meshgrid(line, line)
    radii = np.arange(0.5, 4.5, 0.5)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, g(X, Y), levels=radii ** 2)

    # (원의 반지름, 화살표 개수): 큰 원일수록 더 많이
    for r, n in zip(radii, [8, 8, 12, 12, 16, 16, 24, 24]):
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        px, py = r * np.cos(angles), r * np.sin(angles)
        dx, dy = numerical_gradient(g, px, py)
        plt.quiver(px, py, dx, dy, angles="xy", scale_units="xy", scale=14)

    plt.gca().set_aspect("equal")
    plt.xlim(-3.3, 3.3)
    plt.ylim(-3.3, 3.3)
    plt.title("gradient of x^2 + y^2")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/gradient.png")
    plt.show()

if __name__ == "__main__":
    value = numerical_derivative(f, 3)
    error = abs(value - 6)
    print(f"수치 미분={value:.6f}, 해석적 미분=6, 오차={error:.2e}")
    plot_gradient()