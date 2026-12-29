import numpy as np
import os
import matplotlib.pyplot as plt


class VanillaGD:
    """기본 경사하강법: p = p - lr * grad"""

    def __init__(self, lr=0.1):
        """보폭(lr)을 저장한다."""
        self.lr = lr

    def step(self, p, grad):
        """한 걸음 이동한 새 위치를 반환한다."""
        return p - self.lr * grad

def run(optimizer, start, steps=100):
    """x^2 + y^2 에서 최적화하며 지나온 위치들을 (steps+1, 2)로 반환한다."""
    p = np.array(start, dtype=float)
    path = [p]
    for i in range(steps):
        p = optimizer.step(p, 2 * p)
        path.append(p)
    return np.array(path)


def plot_path(path, filename):
    """등고선 위에 수렴 경로를 점선으로 그려 저장한다."""
    line = np.linspace(-6, 6, 200)
    X, Y = np.meshgrid(line, line)
    plt.figure(figsize=(6, 6))
    plt.contour(X, Y, X ** 2 + Y ** 2, levels=20)
    plt.plot(path[:, 0], path[:, 1], "o--", color="red", markersize=3)
    plt.title(filename)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{filename}.png")
    plt.show()

if __name__ == "__main__":
    path = run(VanillaGD(lr=0.1), [5, 5])
    print("최종 위치:", path[-1])
    print("원점까지 거리:", np.linalg.norm(path[-1]))
    plot_path(path, "gd_path")