import os

import numpy as np
import matplotlib.pyplot as plt

def plot_transform(matrix, filename):
    """단위 원에 2x2 행렬을 적용해 변환 전후를 겹쳐 그리고 저장한다."""
    theta = np.linspace(0, 2 * np.pi, 100)
    circle = np.array([np.cos(theta), np.sin(theta)])
    transformed = matrix @ circle

    plt.figure()
    plt.plot(circle[0], circle[1], color="blue", label="before")
    plt.plot(transformed[0], transformed[1], color="red", label="after")
    plt.axis("equal")
    plt.legend()
    plt.title(filename)
    
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{filename}.png")
    plt.show()

def plot_rotation(angle):
    """회전 R(θ) = [[cosθ, -sinθ], [sinθ, cosθ]] 적용 결과를 저장한다."""
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle), np.cos(angle)]])
    plot_transform(R, "rotation")


def plot_scaling(sx, sy):
    """스케일링 S(sx, sy) = [[sx, 0], [0, sy]] 적용 결과를 저장한다."""
    S = np.array([[sx, 0], [0, sy]])
    plot_transform(S, "scaling")


def plot_shear(k):
    """전단 Sh(k) = [[1, k], [0, 1]] 적용 결과를 저장한다."""
    Sh = np.array([[1, k], [0, 1]])
    plot_transform(Sh, "shear")

def area(points):
    """(2, n) 점들로 이루어진 다각형의 넓이를 반환한다 (신발끈 공식)."""
    x, y = points[0], points[1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def check_det(matrix):
    """det(matrix)와 넓이 비율을 비교해 출력한다."""
    theta = np.linspace(0, 2 * np.pi, 100)
    circle = np.array([np.cos(theta), np.sin(theta)])
    transformed = matrix @ circle

    det = np.linalg.det(matrix)
    ratio = area(transformed) / area(circle)
    error = abs(ratio - abs(det)) / abs(det) * 100
    print(f"det={det:.4f}, ratio={ratio:.4f}, error={error:.4f}%")

def power_iteration(A, tol=1e-6, max_iter=1000):
    """A의 최대 고유값과 고유벡터를 반복 곱셈으로 구한다."""
    np.random.seed(42)
    v = np.random.rand(A.shape[0])
    v = v / np.linalg.norm(v)

    for i in range(max_iter):
        new_v = A @ v
        new_v = new_v / np.linalg.norm(new_v)
        if np.linalg.norm(new_v - v) < tol:
            v = new_v
            break
        v = new_v

    eigenvalue = v @ A @ v
    return eigenvalue, v

def check_eigen(A):
    """Power Iteration 결과를 np.linalg.eig와 비교해 출력한다 (eig는 검증 전용)."""
    value, vector = power_iteration(A)
    values, vectors = np.linalg.eig(A)
    idx = np.argmax(values)
    error = abs(values[idx] - value) / abs(values[idx]) * 100

    print(value, vector)
    print(values[idx], vectors[:, idx])
    print(f"error={error:.4f}%")

if __name__ == "__main__":
    plot_rotation(np.pi / 4)  # 45도
    plot_scaling(2, 0.5)
    plot_shear(1)
    check_det(np.array([[2, 0], [0, 2]]))
    check_eigen(np.array([[4, 1], [1, 3]]))