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


if __name__ == "__main__":
    plot_rotation(np.pi / 4)  # 45도
    plot_scaling(2, 0.5)
    plot_shear(1)